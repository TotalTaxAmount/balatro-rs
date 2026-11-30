use crate::action::Action;
use crate::card::{Card, Edition, Enhancement, Seal, Suit, Value};
use crate::consumable::Consumable;
use crate::error::GameError;
use crate::joker::{jokers_by_rarity, Jokers, Rarity};
use crate::pack::{Pack, PackCategory, PackContent, PackSize};
use crate::planet::{Planetarium, Planets};
use crate::rank::HandRank;
use crate::rng::{Backend, GeneratedItem, RngBackend};
use crate::tarot::Tarot;
use crate::voucher::{discounted, Voucher, Vouchers};
use rand::distributions::WeightedIndex;
use rand::prelude::*;
use std::ops::{Deref, DerefMut};
use strum::IntoEnumIterator;

/// Everything shop generation reads off the `Game`. Bundled into one
/// struct because vouchers made the parameter list unreadable — every
/// field here was already being threaded through positionally.
pub(crate) struct ShopContext<'a> {
    pub planetarium: &'a Planetarium,
    /// Consumables the player already holds — excluded from the roll so
    /// the shop doesn't offer a duplicate.
    pub held_consumables: &'a [Consumable],
    pub held_jokers: &'a [Jokers],
    pub vouchers: &'a Vouchers,
    pub prob_mult: u32,
    pub ante: i32,
    /// Which hand Telescope should guarantee a Planet card for.
    pub most_played: HandRank,
}

impl ShopContext<'_> {
    /// Card slots the shop fills, before packs: 2 by default, more with
    /// Overstock.
    pub(crate) fn card_slots(&self) -> usize {
        DEFAULT_SHOP_CARD_SLOTS + self.vouchers.shop_card_slots_bonus()
    }

    /// Edition probabilities are scaled by both the game-wide probability
    /// multiplier and Hone/Glow Up.
    pub(crate) fn edition_prob_mult(&self) -> u32 {
        self.prob_mult
            .saturating_mul(self.vouchers.edition_rate_mult())
    }
}

#[cfg(test)]
impl<'a> ShopContext<'a> {
    /// Bare context for tests: nothing held, no vouchers redeemed.
    pub(crate) fn for_test(
        planetarium: &'a Planetarium,
        vouchers: &'a Vouchers,
        ante: i32,
    ) -> Self {
        ShopContext {
            planetarium,
            held_consumables: &[],
            held_jokers: &[],
            vouchers,
            prob_mult: 1,
            ante,
            most_played: HandRank::HighCard,
        }
    }
}

const DEFAULT_SHOP_CARD_SLOTS: usize = 2;

/// One item sitting on the shop shelf.
///
/// `cost` is the listed price *before* shop-wide discounts, so a simulated
/// offer can be priced from [`ShopPriced::shop_price`] while an imported
/// offer keeps whatever the client reported. `free` marks an offer the
/// client zeroed (Coupon tag and similar): a free offer always costs $0 and
/// ignores discounts.
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ShopOffer<T> {
    pub item: T,
    pub cost: usize,
    pub free: bool,
    /// True when the offered item is already owned (voucher imports). Such
    /// an offer is shown for fidelity but cannot be bought again.
    pub owned: bool,
    /// The offer's 0-based index in the live client's area, when imported
    /// from a live shop. Jokers/consumables/playing cards share one mixed
    /// `shop.cards` order in the client, while vouchers and packs each have
    /// their own area. Simulated offers leave this `None`.
    #[cfg_attr(feature = "serde", serde(default))]
    pub client_index: Option<usize>,
}

/// The listed price of an item before any shop-wide discount.
///
/// This is only used to populate simulated offers; imported offers carry the
/// client's cost verbatim.
pub trait ShopPriced {
    fn shop_price(&self) -> usize;
}

impl ShopPriced for Jokers {
    fn shop_price(&self) -> usize {
        self.cost()
    }
}

impl ShopPriced for Consumable {
    fn shop_price(&self) -> usize {
        self.cost()
    }
}

impl ShopPriced for Card {
    fn shop_price(&self) -> usize {
        self.shop_cost()
    }
}

impl ShopPriced for Pack {
    fn shop_price(&self) -> usize {
        self.cost()
    }
}

impl ShopPriced for Voucher {
    fn shop_price(&self) -> usize {
        self.cost()
    }
}

impl<T> ShopOffer<T> {
    /// A normal offer priced from an item's listed cost.
    pub fn new(item: T) -> Self
    where
        T: ShopPriced,
    {
        Self {
            cost: item.shop_price(),
            item,
            free: false,
            owned: false,
            client_index: None,
        }
    }

    /// An offer with an explicit cost, as reported by the live client.
    pub fn with_cost(item: T, cost: usize, free: bool) -> Self {
        Self {
            item,
            cost,
            free,
            owned: false,
            client_index: None,
        }
    }

    /// An offer with an explicit cost and ownership state (vouchers).
    pub fn with_owned(item: T, cost: usize, free: bool, owned: bool) -> Self {
        Self {
            item,
            cost,
            free,
            owned,
            client_index: None,
        }
    }

    /// Attach the live client's 0-based offer index. Used by live imports so
    /// wrappers can address the exact shelf slot the client will buy.
    pub fn at_client_index(mut self, index: usize) -> Self {
        self.client_index = Some(index);
        self
    }

    /// The live client's offer index, or `None` for simulated offers.
    pub fn client_index(&self) -> Option<usize> {
        self.client_index
    }

    /// What this offer costs right now. Free offers are always $0; otherwise
    /// the shop-wide discount (Clearance Sale / Liquidation) applies.
    pub fn effective_cost(&self, discount_pct: usize) -> usize {
        if self.free {
            0
        } else {
            discounted(self.cost, discount_pct)
        }
    }
}

impl<T: ShopPriced> From<T> for ShopOffer<T> {
    fn from(item: T) -> Self {
        Self::new(item)
    }
}

impl<T> Deref for ShopOffer<T> {
    type Target = T;

    fn deref(&self) -> &T {
        &self.item
    }
}

impl<T> DerefMut for ShopOffer<T> {
    fn deref_mut(&mut self) -> &mut T {
        &mut self.item
    }
}

pub type JokerOffer = ShopOffer<Jokers>;
pub type ConsumableOffer = ShopOffer<Consumable>;
pub type CardOffer = ShopOffer<Card>;
pub type PackOffer = ShopOffer<Pack>;
pub type VoucherOffer = ShopOffer<Voucher>;

#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[derive(Debug, Clone, Default)]
pub struct Shop {
    pub jokers: Vec<JokerOffer>,
    pub consumables: Vec<ConsumableOffer>,
    /// Playing cards for sale. Always empty until Magic Trick is redeemed.
    #[cfg_attr(feature = "serde", serde(default))]
    pub cards: Vec<CardOffer>,
    pub packs: Vec<PackOffer>,
    /// This ante's voucher offers, in display order. Vanilla offers one per
    /// ante, but the Voucher tag adds another, so this is a list.
    #[cfg_attr(feature = "serde", serde(default))]
    pub vouchers: Vec<VoucherOffer>,
}

impl Shop {
    pub fn new() -> Self {
        Self::default()
    }
}

impl Shop {
    pub(crate) fn refresh_cards(&mut self, ctx: &ShopContext, backend: &mut Backend) {
        self.jokers.clear();
        self.consumables.clear();
        self.cards.clear();

        let mut excl_jokers: Vec<Jokers> = ctx.held_jokers.to_vec();
        let mut excl_tarots: Vec<Tarot> = ctx
            .held_consumables
            .iter()
            .filter_map(|c| {
                if let Consumable::Tarot(t) = c {
                    Some(*t)
                } else {
                    None
                }
            })
            .collect();
        let mut excl_planets: Vec<Planets> = ctx
            .held_consumables
            .iter()
            .filter_map(|c| {
                if let Consumable::Planet(p) = c {
                    Some(*p)
                } else {
                    None
                }
            })
            .collect();

        for _ in 0..ctx.card_slots() {
            match backend.gen_shop_item(ctx, &excl_jokers, &excl_tarots, &excl_planets) {
                GeneratedItem::Joker(joker) => {
                    excl_jokers.push(joker.clone());
                    self.jokers.push(joker.into());
                }
                GeneratedItem::Consumable(c) => {
                    match &c {
                        Consumable::Tarot(t) => excl_tarots.push(*t),
                        Consumable::Planet(p) => excl_planets.push(*p),
                        Consumable::Spectral(_) => {}
                    }
                    self.consumables.push(c.into());
                }
                GeneratedItem::PlayingCard(card) => self.cards.push(card.into()),
            }
        }
    }

    /// Fills any card slots the shop has gained since it was stocked,
    /// leaving what's already on the shelf alone. Redeeming Overstock
    /// mid-shop is the only thing that widens a live shop.
    pub(crate) fn top_up_cards(&mut self, ctx: &ShopContext, backend: &mut Backend) {
        let filled = self.jokers.len() + self.consumables.len() + self.cards.len();
        let mut excl_jokers: Vec<Jokers> = ctx.held_jokers.to_vec();
        excl_jokers.extend(self.jokers.iter().map(|offer| offer.item.clone()));
        let mut excl_tarots: Vec<Tarot> = Vec::new();
        let mut excl_planets: Vec<Planets> = Vec::new();
        for c in ctx
            .held_consumables
            .iter()
            .chain(self.consumables.iter().map(|offer| &offer.item))
        {
            match c {
                Consumable::Tarot(t) => excl_tarots.push(*t),
                Consumable::Planet(p) => excl_planets.push(*p),
                Consumable::Spectral(_) => {}
            }
        }

        for _ in filled..ctx.card_slots() {
            match backend.gen_shop_item(ctx, &excl_jokers, &excl_tarots, &excl_planets) {
                GeneratedItem::Joker(joker) => {
                    excl_jokers.push(joker.clone());
                    self.jokers.push(joker.into());
                }
                GeneratedItem::Consumable(c) => {
                    match &c {
                        Consumable::Tarot(t) => excl_tarots.push(*t),
                        Consumable::Planet(p) => excl_planets.push(*p),
                        Consumable::Spectral(_) => {}
                    }
                    self.consumables.push(c.into());
                }
                GeneratedItem::PlayingCard(card) => self.cards.push(card.into()),
            }
        }
    }

    pub(crate) fn refresh(&mut self, ctx: &ShopContext, backend: &mut Backend) {
        self.refresh_cards(ctx, backend);

        let p1 = backend.gen_pack(ctx, None);
        let exclude = (&p1.category, &p1.size);
        let p2 = backend.gen_pack(ctx, Some(exclude));
        self.packs = vec![p1.into(), p2.into()];
        for offer in &mut self.packs {
            apply_telescope(&mut offer.item, ctx);
        }
    }

    pub(crate) fn joker_from_index(&self, i: usize) -> Option<Jokers> {
        self.jokers.get(i).map(|offer| offer.item.clone())
    }

    pub(crate) fn consumable_from_index(&self, i: usize) -> Option<Consumable> {
        self.consumables.get(i).map(|offer| offer.item.clone())
    }

    pub(crate) fn pack_from_index(&self, i: usize) -> Option<Pack> {
        self.packs.get(i).map(|offer| offer.item.clone())
    }

    pub(crate) fn card_from_index(&self, i: usize) -> Option<Card> {
        self.cards.get(i).map(|offer| offer.item)
    }

    pub(crate) fn joker_offer(&self, joker: &Jokers) -> Option<&JokerOffer> {
        self.jokers.iter().find(|offer| offer.item == *joker)
    }

    pub(crate) fn consumable_offer(&self, consumable: &Consumable) -> Option<&ConsumableOffer> {
        self.consumables
            .iter()
            .find(|offer| offer.item == *consumable)
    }

    pub(crate) fn card_offer(&self, card: &Card) -> Option<&CardOffer> {
        self.cards.iter().find(|offer| offer.item.id == card.id)
    }

    pub(crate) fn pack_offer(&self, pack: &Pack) -> Option<&PackOffer> {
        self.packs.iter().find(|offer| offer.item == *pack)
    }

    pub(crate) fn voucher_offer(&self, voucher: &Voucher) -> Option<&VoucherOffer> {
        self.vouchers.iter().find(|offer| offer.item == *voucher)
    }

    pub(crate) fn buy_joker(&mut self, joker: &Jokers) -> Result<Jokers, GameError> {
        let i = self
            .jokers
            .iter()
            .position(|offer| offer.item == *joker)
            .ok_or(GameError::NoJokerMatch)?;
        Ok(self.jokers.remove(i).item)
    }

    pub(crate) fn buy_consumable(
        &mut self,
        consumable: &Consumable,
    ) -> Result<Consumable, GameError> {
        let i = self
            .consumables
            .iter()
            .position(|offer| offer.item == *consumable)
            .ok_or(GameError::NoConsumableMatch)?;
        Ok(self.consumables.remove(i).item)
    }

    pub(crate) fn buy_pack(&mut self, pack: &Pack) -> Result<Pack, GameError> {
        let i = self
            .packs
            .iter()
            .position(|offer| offer.item == *pack)
            .ok_or(GameError::InvalidAction)?;
        Ok(self.packs.remove(i).item)
    }

    pub(crate) fn buy_card(&mut self, card: &Card) -> Result<Card, GameError> {
        let i = self
            .cards
            .iter()
            .position(|offer| offer.item.id == card.id)
            .ok_or(GameError::NoCardMatch)?;
        Ok(self.cards.remove(i).item)
    }

    /// Takes the offered voucher off the shelf, leaving the other offers
    /// (the Voucher tag may put more than one up) untouched.
    pub(crate) fn buy_voucher(&mut self, voucher: &Voucher) -> Result<Voucher, GameError> {
        let i = self
            .vouchers
            .iter()
            .position(|offer| offer.item == *voucher)
            .ok_or(GameError::NoVoucherMatch)?;
        Ok(self.vouchers.remove(i).item)
    }

    pub(crate) fn gen_moves_buy_joker(
        &self,
        balance: usize,
        vouchers: &Vouchers,
    ) -> Option<impl Iterator<Item = Action>> {
        if self.jokers.is_empty() {
            return None;
        }
        let discount = vouchers.discount_pct();
        let buys = self
            .jokers
            .clone()
            .into_iter()
            .filter(move |offer| offer.effective_cost(discount) <= balance)
            .map(|offer| Action::BuyJoker(offer.item));
        Some(buys)
    }

    pub(crate) fn gen_moves_buy_consumable(
        &self,
        balance: usize,
        consumable_slots: usize,
        held: usize,
        vouchers: &Vouchers,
    ) -> Option<impl Iterator<Item = Action>> {
        if self.consumables.is_empty() || held >= consumable_slots {
            return None;
        }
        let discount = vouchers.discount_pct();
        let buys = self
            .consumables
            .clone()
            .into_iter()
            .filter(move |offer| offer.effective_cost(discount) <= balance)
            .map(|offer| Action::BuyConsumable(offer.item));
        Some(buys)
    }

    pub(crate) fn gen_moves_buy_pack(
        &self,
        balance: usize,
        vouchers: &Vouchers,
    ) -> Option<impl Iterator<Item = Action>> {
        if self.packs.is_empty() {
            return None;
        }
        let discount = vouchers.discount_pct();
        let buys = self
            .packs
            .clone()
            .into_iter()
            .filter(move |offer| offer.effective_cost(discount) <= balance)
            .map(|offer| Action::BuyPack(offer.item));
        Some(buys)
    }

    pub(crate) fn gen_moves_buy_card(
        &self,
        balance: usize,
        vouchers: &Vouchers,
    ) -> Option<impl Iterator<Item = Action>> {
        if self.cards.is_empty() {
            return None;
        }
        let discount = vouchers.discount_pct();
        let buys = self
            .cards
            .clone()
            .into_iter()
            .filter(move |offer| offer.effective_cost(discount) <= balance)
            .map(|offer| Action::BuyPlayingCard(offer.item));
        Some(buys)
    }

    pub(crate) fn gen_moves_buy_voucher(
        &self,
        balance: usize,
    ) -> Option<impl Iterator<Item = Action>> {
        // Vouchers are never discounted, so no `Vouchers` argument here.
        let offers: Vec<Voucher> = self
            .vouchers
            .iter()
            .filter(|offer| offer.effective_cost(0) <= balance)
            .map(|offer| offer.item)
            .collect();
        if offers.is_empty() {
            return None;
        }
        Some(offers.into_iter().map(Action::BuyVoucher))
    }
}

/// Telescope guarantees the most played hand's Planet card in every
/// Celestial Pack. Applied after generation so it works the same for both
/// RNG backends.
pub(crate) fn apply_telescope(pack: &mut Pack, ctx: &ShopContext) {
    if !ctx.vouchers.telescope() || pack.category != PackCategory::Celestial {
        return;
    }
    let Some(wanted) = Planets::iter().find(|p| p.hand_rank() == ctx.most_played) else {
        return;
    };
    if pack
        .contents
        .iter()
        .any(|c| matches!(c, PackContent::Planet(p) if *p == wanted))
    {
        return;
    }
    if let Some(first) = pack.contents.first_mut() {
        *first = PackContent::Planet(wanted);
    }
}

pub(crate) fn gen_edition(prob_mult: u32, rng: &mut impl Rng, allow_negative: bool) -> Edition {
    if allow_negative && rng.gen_ratio(3u32.saturating_mul(prob_mult).min(1000), 1000) {
        return Edition::Negative;
    }
    if rng.gen_ratio(3u32.saturating_mul(prob_mult).min(1000), 1000) {
        return Edition::Polychrome;
    }
    if rng.gen_ratio(14u32.saturating_mul(prob_mult).min(1000), 1000) {
        return Edition::Holographic;
    }
    if rng.gen_ratio(20u32.saturating_mul(prob_mult).min(1000), 1000) {
        return Edition::Foil;
    }
    Edition::Base
}

/// A shop playing card (Magic Trick). Plain unless Illusion is also
/// redeemed, which is the only thing that lets it roll an enhancement,
/// edition, or seal.
pub(crate) fn gen_shop_playing_card(prob_mult: u32, illusion: bool, rng: &mut impl Rng) -> Card {
    if illusion {
        return gen_random_playing_card(prob_mult, rng, false, None);
    }
    let values: Vec<Value> = Value::iter().collect();
    let suits: Vec<Suit> = Suit::iter().collect();
    let v = values[rng.gen_range(0..values.len())];
    let s = suits[rng.gen_range(0..suits.len())];
    Card::new(v, s)
}

pub(crate) fn gen_random_playing_card(
    prob_mult: u32,
    rng: &mut impl Rng,
    force_enhance: bool,
    force_values: Option<&[Value]>,
) -> Card {
    let values: Vec<Value> = Value::iter()
        .filter(|v| force_values.is_none_or(|fv| fv.contains(v)))
        .collect();
    let suits: Vec<Suit> = Suit::iter().collect();
    let v = values[rng.gen_range(0..values.len())];
    let s = suits[rng.gen_range(0..suits.len())];
    let mut card = Card::new(v, s);

    if rng.gen_ratio(1, 5) || force_enhance {
        const ENHANCEMENTS: [Enhancement; 8] = [
            Enhancement::Bonus,
            Enhancement::Mult,
            Enhancement::Wild,
            Enhancement::Glass,
            Enhancement::Steel,
            Enhancement::Stone,
            Enhancement::Gold,
            Enhancement::Lucky,
        ];
        card.enhancement = Some(ENHANCEMENTS[rng.gen_range(0..ENHANCEMENTS.len())]);
    }

    card.edition = gen_edition(prob_mult, rng, false);

    if rng.gen_ratio(1, 10) {
        const SEALS: [Seal; 4] = [Seal::Gold, Seal::Red, Seal::Blue, Seal::Purple];
        card.seal = Some(SEALS[rng.gen_range(0..SEALS.len())]);
    }

    card
}

#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[derive(Debug, Clone)]
pub(crate) struct JokerGenerator {
    pub(crate) showman: bool,
}

impl JokerGenerator {
    pub(crate) fn new() -> Self {
        JokerGenerator { showman: false }
    }

    // Randomly generate rarity of new joker.
    // 70% chance Common, 25% chance Uncommon, 5% chance Rare.
    // Legendary can only appear from Soul Spectral Card.
    fn gen_rarity(&self, rng: &mut impl Rng) -> Rarity {
        let choices = [Rarity::Common, Rarity::Uncommon, Rarity::Rare];
        let weights = [70u32, 25, 5];
        let dist = WeightedIndex::new(weights).unwrap();
        choices[dist.sample(rng)]
    }

    pub(crate) fn gen_joker(
        &self,
        prob_mult: u32,
        exclude: &[Jokers],
        rng: &mut impl Rng,
    ) -> Jokers {
        let rarity = self.gen_rarity(rng);
        self.gen_joker_of_rarity(prob_mult, exclude, rarity, rng)
    }

    pub(crate) fn gen_joker_of_rarity(
        &self,
        prob_mult: u32,
        exclude: &[Jokers],
        rarity: Rarity,
        rng: &mut impl Rng,
    ) -> Jokers {
        let all = jokers_by_rarity(rarity);
        let choices: Vec<_> = all
            .iter()
            .filter(|j| {
                self.showman
                    || !exclude
                        .iter()
                        .any(|e| std::mem::discriminant(e) == std::mem::discriminant(*j))
            })
            .cloned()
            .collect();
        let choices = if choices.is_empty() { all } else { choices };
        let i = rng.gen_range(0..choices.len());
        let mut joker = choices[i].clone();
        joker.set_edition(gen_edition(prob_mult, rng, true));
        joker.set_instance_id(crate::joker::mint_joker_id());
        crate::joker::roll_discard_selector(rng, &mut joker);
        joker
    }

    pub(crate) fn clone_joker(&self, j: Jokers, rng: &mut impl Rng) -> Jokers {
        let mut joker = j.to_owned();
        joker.set_instance_id(crate::joker::mint_joker_id());
        crate::joker::roll_discard_selector(rng, &mut joker);
        joker
    }
}

#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[derive(Debug, Clone)]
pub(crate) struct ConsumableGenerator {}

impl ConsumableGenerator {
    pub(crate) fn new() -> Self {
        ConsumableGenerator {}
    }

    /// Generate a random planet, excluding secret planets unless their hand has been played,
    /// and excluding any already-picked planets.
    pub(crate) fn gen_planet(
        &self,
        planetarium: &Planetarium,
        exclude: &[Planets],
        rng: &mut impl Rng,
    ) -> Planets {
        let available: Vec<Planets> = Planets::iter()
            .filter(|p| {
                if exclude.contains(p) {
                    return false;
                }
                if p.is_secret() {
                    planetarium.level(p.hand_rank()).plays > 0
                } else {
                    true
                }
            })
            .collect();
        if available.is_empty() {
            return self.gen_planet(planetarium, &[], rng);
        }
        let i = rng.gen_range(0..available.len());
        available[i]
    }

    pub(crate) fn gen_planet_consumable(
        &self,
        planetarium: &Planetarium,
        exclude: &[Planets],
        rng: &mut impl Rng,
    ) -> Consumable {
        Consumable::Planet(self.gen_planet(planetarium, exclude, rng))
    }

    fn gen_tarot(&self, exclude: &[Tarot], rng: &mut impl Rng) -> Tarot {
        let all: Vec<Tarot> = Tarot::iter().collect();
        let choices: Vec<_> = all.iter().filter(|t| !exclude.contains(t)).collect();
        let choices = if choices.is_empty() {
            all.iter().collect()
        } else {
            choices
        };
        let i = rng.gen_range(0..choices.len());
        *choices[i]
    }

    pub(crate) fn gen_tarot_consumable(&self, exclude: &[Tarot], rng: &mut impl Rng) -> Consumable {
        Consumable::Tarot(self.gen_tarot(exclude, rng))
    }
}

#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[derive(Debug, Clone)]
pub(crate) struct PackGenerator {}

impl PackGenerator {
    // Weighted random pack selection per spec (real per-mille weights from
    // balatro-seed/src/pools.rs's PACKS table, scaled *100 so every category,
    // including Spectral's 0.07 Mega weight, is an exact integer):
    // Standard/Arcana/Celestial: Normal=4.0, Jumbo=2.0, Mega=0.5 -> 400,200,50
    // Buffoon: Normal=1.2, Jumbo=0.6, Mega=0.15 -> 120,60,15
    // Spectral: Normal=0.6, Jumbo=0.3, Mega=0.07 -> 60,30,7
    pub(crate) fn gen_pack(
        &self,
        planetarium: &Planetarium,
        prob_mult: u32,
        exclude: Option<(&PackCategory, &PackSize)>,
        held_jokers: &[Jokers],
        rng: &mut impl Rng,
    ) -> Pack {
        #[rustfmt::skip]
        let all_choices: &[(PackCategory, PackSize, u32)] = &[
            (PackCategory::Standard,  PackSize::Normal, 400),
            (PackCategory::Standard,  PackSize::Jumbo,  200),
            (PackCategory::Standard,  PackSize::Mega,    50),
            (PackCategory::Arcana,    PackSize::Normal, 400),
            (PackCategory::Arcana,    PackSize::Jumbo,  200),
            (PackCategory::Arcana,    PackSize::Mega,    50),
            (PackCategory::Celestial, PackSize::Normal, 400),
            (PackCategory::Celestial, PackSize::Jumbo,  200),
            (PackCategory::Celestial, PackSize::Mega,    50),
            (PackCategory::Buffoon,   PackSize::Normal, 120),
            (PackCategory::Buffoon,   PackSize::Jumbo,   60),
            (PackCategory::Buffoon,   PackSize::Mega,    15),
            (PackCategory::Spectral,  PackSize::Normal,  60),
            (PackCategory::Spectral,  PackSize::Jumbo,   30),
            (PackCategory::Spectral,  PackSize::Mega,     7),
        ];

        let choices: Vec<&(PackCategory, PackSize, u32)> = all_choices
            .iter()
            .filter(|(cat, sz, _)| exclude.is_none_or(|(ec, es)| cat != ec || sz != es))
            .collect();

        let weights: Vec<u32> = choices.iter().map(|(_, _, w)| *w).collect();
        let dist = WeightedIndex::new(&weights).unwrap();
        let idx = dist.sample(rng);
        let (category, size, _) = choices[idx];

        self.gen_pack_of(planetarium, prob_mult, *category, *size, held_jokers, rng)
    }

    /// Build a pack of a fixed category and size. Used by tag-granted packs,
    /// which skip the category roll but keep the normal contents path.
    pub(crate) fn gen_pack_of(
        &self,
        planetarium: &Planetarium,
        prob_mult: u32,
        category: PackCategory,
        size: PackSize,
        held_jokers: &[Jokers],
        rng: &mut impl Rng,
    ) -> Pack {
        // Shared with `RealBackend` (`rng.rs`) so Fast/Real modes can never disagree
        // on pack content counts - Buffoon and Spectral share the smaller 2/4/4
        // shape, everything else is 3/5/5.
        let count = balatro_seed::pack_card_count(category, size) as usize;
        let contents =
            self.gen_contents(&category, count, planetarium, prob_mult, held_jokers, rng);

        Pack {
            category,
            size,
            contents,
        }
    }

    fn gen_contents(
        &self,
        category: &PackCategory,
        count: usize,
        planetarium: &Planetarium,
        prob_mult: u32,
        held_jokers: &[Jokers],
        rng: &mut impl Rng,
    ) -> Vec<PackContent> {
        let joker_gen = JokerGenerator::new();
        let consumable_gen = ConsumableGenerator {};

        match category {
            PackCategory::Arcana => (0..count)
                .map(|_| PackContent::Tarot(crate::tarot::random_tarot(rng)))
                .collect(),
            PackCategory::Celestial => {
                let mut exclude: Vec<Planets> = vec![];
                (0..count)
                    .map(|_| {
                        let planet = consumable_gen.gen_planet(planetarium, &exclude, rng);
                        exclude.push(planet);
                        PackContent::Planet(planet)
                    })
                    .collect()
            }
            PackCategory::Buffoon => {
                let mut seen: Vec<Jokers> = held_jokers.to_vec();
                (0..count)
                    .map(|_| {
                        let joker = joker_gen.gen_joker(prob_mult, &seen, rng);
                        seen.push(joker.clone());
                        PackContent::Joker(joker)
                    })
                    .collect()
            }
            PackCategory::Standard => (0..count)
                .map(|_| {
                    PackContent::PlayingCard(gen_random_playing_card(prob_mult, rng, false, None))
                })
                .collect(),
            PackCategory::Spectral => (0..count)
                .map(|_| PackContent::Spectral(crate::spectral::random_spectral(rng)))
                .collect(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rng::FastBackend;
    use rand_chacha::ChaCha8Rng;

    fn fast_backend() -> Backend {
        Backend::Fast(FastBackend::new(ChaCha8Rng::from_entropy()))
    }

    #[test]
    fn test_shop_refresh() {
        let mut shop = Shop::new();
        let planetarium = Planetarium::new();
        assert_eq!(shop.jokers.len(), 0);
        assert_eq!(shop.packs.len(), 0);
        let vouchers = Vouchers::new();
        let ctx = ShopContext::for_test(&planetarium, &vouchers, 1);
        shop.refresh(&ctx, &mut fast_backend());
        assert_eq!(shop.jokers.len() + shop.consumables.len(), 2);
        assert_eq!(shop.packs.len(), 2);
    }

    #[test]
    fn test_shop_buy_joker() {
        let mut shop = Shop::new();
        let j1 = jokers_by_rarity(Rarity::Common)[0].clone();
        shop.jokers = vec![j1.clone().into()];
        assert_eq!(shop.joker_from_index(0).expect("first joker"), j1.clone());
        shop.buy_joker(&j1).expect("buy joker");
    }

    #[test]
    fn test_shop_buy_joker_disambiguates_duplicates_by_instance_id() {
        // Two copies of the same joker variant, distinguishable only by
        // instance_id (same as real shop generation would produce). Without
        // instance-id-sensitive equality, `buy_joker`'s `.position()` lookup
        // can't tell them apart and may remove the wrong one.
        let mut j1 = jokers_by_rarity(Rarity::Common)[0].clone();
        let mut j2 = j1.clone();
        j1.set_instance_id(1);
        j2.set_instance_id(2);

        let mut shop = Shop::new();
        shop.jokers = vec![j1.clone().into(), j2.clone().into()];

        let bought = shop.buy_joker(&j2).expect("buy joker");
        assert_eq!(bought.instance_id(), 2);
        assert_eq!(shop.jokers.len(), 1);
        assert_eq!(shop.jokers[0].instance_id(), 1);
    }

    #[test]
    fn test_shop_buy_consumable() {
        let mut shop = Shop::new();
        shop.consumables = vec![Consumable::Planet(Planets::Mercury).into()];
        assert_eq!(shop.consumables.len(), 1);
        let c1 = shop.consumables[0].item.clone();
        shop.buy_consumable(&c1).expect("buy consumable");
        assert_eq!(shop.consumables.len(), 0);
    }

    #[test]
    fn test_shop_buy_pack() {
        let mut shop = Shop::new();
        let planetarium = Planetarium::new();
        let vouchers = Vouchers::new();
        let ctx = ShopContext::for_test(&planetarium, &vouchers, 1);
        shop.refresh(&ctx, &mut fast_backend());
        assert_eq!(shop.packs.len(), 2);
        let p1 = shop.packs[0].clone();
        let bought = shop.buy_pack(&p1).expect("buy pack");
        assert_eq!(bought.category, p1.category);
        assert_eq!(shop.packs.len(), 1);
    }

    #[test]
    fn test_generation_prices_offers_from_listed_costs() {
        let mut shop = Shop::new();
        let planetarium = Planetarium::new();
        let vouchers = Vouchers::new();
        let ctx = ShopContext::for_test(&planetarium, &vouchers, 1);
        shop.refresh(&ctx, &mut fast_backend());

        for offer in shop.jokers.iter() {
            assert_eq!(offer.cost, offer.item.cost());
            assert!(!offer.free);
        }
        for offer in shop.consumables.iter() {
            assert_eq!(offer.cost, offer.item.cost());
            assert!(!offer.free);
        }
        for offer in shop.packs.iter() {
            assert_eq!(offer.cost, offer.item.cost());
            assert!(!offer.free);
            assert!(!offer.contents.is_empty());
        }
    }

    #[test]
    fn test_offer_effective_cost_applies_discount_only_when_not_free() {
        let card = Card::new(Value::Ace, Suit::Spade);
        let offered = CardOffer::with_cost(card, 6, false);
        assert_eq!(offered.effective_cost(0), 6);
        assert_eq!(offered.effective_cost(25), 4);
        assert_eq!(offered.effective_cost(50), 3);

        let free = CardOffer::with_cost(card, 6, true);
        assert_eq!(free.effective_cost(0), 0);
        assert_eq!(free.effective_cost(50), 0, "free offers ignore discounts");
    }

    #[test]
    fn test_offer_order_and_free_offer_are_preserved() {
        let j1 = jokers_by_rarity(Rarity::Common)[0].clone();
        let mut j2 = jokers_by_rarity(Rarity::Common)[1].clone();
        j2.set_instance_id(99);
        let mut shop = Shop::new();
        shop.jokers = vec![j1.clone().into(), j2.clone().into()];
        shop.jokers[0].free = true;
        shop.jokers[0].cost = 8;

        assert_eq!(shop.joker_from_index(0), Some(j1.clone()));
        assert_eq!(shop.joker_from_index(1), Some(j2.clone()));
        let vouchers = Vouchers::new();
        let moves: Vec<Action> = shop
            .gen_moves_buy_joker(0, &vouchers)
            .expect("free joker is affordable")
            .collect();
        assert_eq!(moves, vec![Action::BuyJoker(j1)]);
    }

    #[test]
    fn test_simulated_offers_have_no_client_index() {
        let mut shop = Shop::new();
        let planetarium = Planetarium::new();
        let vouchers = Vouchers::new();
        let ctx = ShopContext::for_test(&planetarium, &vouchers, 1);
        shop.refresh(&ctx, &mut fast_backend());

        assert!(
            shop.jokers
                .iter()
                .all(|offer| offer.client_index().is_none())
                && shop
                    .consumables
                    .iter()
                    .all(|offer| offer.client_index().is_none())
                && shop
                    .cards
                    .iter()
                    .all(|offer| offer.client_index().is_none())
                && shop
                    .packs
                    .iter()
                    .all(|offer| offer.client_index().is_none()),
            "simulated offers must not claim a live shelf slot"
        );
    }

    #[test]
    fn test_imported_offers_keep_their_client_index() {
        let card = Card::new(Value::Ace, Suit::Spade);
        let imported = CardOffer::with_cost(card, 6, false).at_client_index(3);
        assert_eq!(imported.client_index(), Some(3));
        assert_eq!(imported.cost, 6);

        // Serde round-trips the index and defaults it for older payloads.
        let json = serde_json::to_value(&imported).expect("serialize offer");
        assert_eq!(json["client_index"], 3);
        let restored: CardOffer = serde_json::from_value(json).expect("deserialize offer");
        assert_eq!(restored.client_index(), Some(3));
        let mut legacy = serde_json::to_value(&imported).expect("serialize offer");
        legacy
            .as_object_mut()
            .expect("object")
            .remove("client_index");
        let restored: CardOffer = serde_json::from_value(legacy).expect("legacy offer");
        assert_eq!(restored.client_index(), None);
    }

    #[test]
    fn test_multiple_voucher_offers_are_independently_buyable() {
        let mut shop = Shop::new();
        shop.vouchers = vec![Voucher::Blank.into(), Voucher::Grabber.into()];
        let moves: Vec<Action> = shop
            .gen_moves_buy_voucher(0)
            .map(|moves| moves.collect())
            .unwrap_or_default();
        // Both cost $10, so neither is affordable at $0.
        assert!(moves.is_empty());

        let moves: Vec<Action> = shop
            .gen_moves_buy_voucher(10)
            .expect("voucher offers exist")
            .collect();
        assert_eq!(
            moves,
            vec![
                Action::BuyVoucher(Voucher::Blank),
                Action::BuyVoucher(Voucher::Grabber),
            ]
        );

        shop.buy_voucher(&Voucher::Blank).expect("buy first");
        assert_eq!(shop.vouchers.len(), 1);
        assert_eq!(shop.vouchers[0].item, Voucher::Grabber);
    }

    #[test]
    fn test_secret_planet_gating() {
        let planetarium = Planetarium::new();
        let gen = ConsumableGenerator::new();
        for _ in 0..500 {
            let c = gen.gen_planet_consumable(&planetarium, &[], &mut rand::thread_rng());
            let Consumable::Planet(planet) = c else {
                continue;
            };
            assert!(
                !planet.is_secret(),
                "secret planet generated before discovery"
            );
        }
    }

    #[test]
    fn test_gen_moves_buy_consumable_slots_full() {
        let mut shop = Shop::new();
        let planetarium = Planetarium::new();
        let vouchers = Vouchers::new();
        let ctx = ShopContext::for_test(&planetarium, &vouchers, 1);
        shop.refresh(&ctx, &mut fast_backend());
        // slots full (held == consumable_slots)
        let moves = shop.gen_moves_buy_consumable(100, 2, 2, &vouchers);
        assert!(moves.is_none());
    }

    #[test]
    fn test_gen_moves_buy_consumable_no_funds() {
        let mut shop = Shop::new();
        let planetarium = Planetarium::new();
        let vouchers = Vouchers::new();
        let ctx = ShopContext::for_test(&planetarium, &vouchers, 1);
        shop.refresh(&ctx, &mut fast_backend());
        // 0 money can't afford any planet ($3)
        let moves: Option<Vec<Action>> = shop
            .gen_moves_buy_consumable(0, 2, 0, &vouchers)
            .map(|i| i.collect());
        assert!(moves.is_none_or(|v| v.is_empty()));
    }

    #[test]
    fn test_pack_gen_produces_valid_packs() {
        let planetarium = Planetarium::new();
        let gen = PackGenerator {};
        for _ in 0..50 {
            let pack = gen.gen_pack(&planetarium, 1, None, &[], &mut rand::thread_rng());
            let expected_count = balatro_seed::pack_card_count(pack.category, pack.size) as usize;
            assert_eq!(pack.contents.len(), expected_count);
        }
    }

    #[test]
    fn test_pack_gen_can_produce_valid_spectral_packs() {
        let planetarium = Planetarium::new();
        let gen = PackGenerator {};
        let mut saw_spectral = false;
        for _ in 0..200 {
            let pack = gen.gen_pack(&planetarium, 1, None, &[], &mut rand::thread_rng());
            if pack.category != PackCategory::Spectral {
                continue;
            }
            saw_spectral = true;
            let expected_count = balatro_seed::pack_card_count(pack.category, pack.size) as usize;
            assert_eq!(pack.contents.len(), expected_count);
            for content in &pack.contents {
                let PackContent::Spectral(s) = content else {
                    panic!("Spectral pack produced non-Spectral content: {content:?}");
                };
                assert!(!s.is_rare(), "{s:?} should never appear in a normal draw");
            }
        }
        assert!(
            saw_spectral,
            "expected at least one Spectral pack in 200 draws"
        );
    }

    #[test]
    fn test_gen_joker_rarity_distribution_roughly_matches_weights() {
        use rand::SeedableRng;
        let mut rng = ChaCha8Rng::seed_from_u64(1234);
        let gen = JokerGenerator::new();
        let n = 2000;
        let mut common = 0;
        let mut uncommon = 0;
        let mut rare = 0;
        for _ in 0..n {
            match gen.gen_joker(1, &[], &mut rng).rarity() {
                Rarity::Common => common += 1,
                Rarity::Uncommon => uncommon += 1,
                Rarity::Rare => rare += 1,
                Rarity::Legendary => panic!("gen_joker should never roll Legendary"),
            }
        }
        // Generous bands around the intended 70/25/5 split - wide enough to
        // never flake, tight enough to catch the roll being broken/reverted
        // to Common-only.
        assert!(
            (1200..1900).contains(&common),
            "expected ~70% Common, got {common}/{n}"
        );
        assert!(
            (300..800).contains(&uncommon),
            "expected ~25% Uncommon, got {uncommon}/{n}"
        );
        assert!(
            (10..250).contains(&rare),
            "expected ~5% Rare, got {rare}/{n}"
        );
    }

    #[test]
    fn test_showman_allows_duplicate_joker_generation() {
        use rand::SeedableRng;
        let excluded = Jokers::TheJoker(balatro_types::joker::TheJoker::default());
        let exclude = vec![excluded.clone()];
        let mut rng = ChaCha8Rng::seed_from_u64(7);

        let normal = JokerGenerator::new();
        for _ in 0..500 {
            let joker = normal.gen_joker_of_rarity(1, &exclude, Rarity::Common, &mut rng);
            assert_ne!(joker.id(), excluded.id());
        }

        let mut showman = JokerGenerator::new();
        showman.showman = true;
        let mut saw_duplicate = false;
        for _ in 0..500 {
            let joker = showman.gen_joker_of_rarity(1, &exclude, Rarity::Common, &mut rng);
            if joker.id() == excluded.id() {
                saw_duplicate = true;
                break;
            }
        }
        assert!(
            saw_duplicate,
            "Showman should allow an owned joker to appear"
        );
    }

    #[test]
    fn test_gen_edition_playing_cards_never_negative() {
        use rand::SeedableRng;
        let mut rng = ChaCha8Rng::seed_from_u64(42);
        // prob_mult saturates every gen_ratio numerator at 1000/1000 (always true);
        // with allow_negative=false this should fall through to Polychrome instead.
        for _ in 0..500 {
            assert_ne!(gen_edition(400, &mut rng, false), Edition::Negative);
        }
    }

    #[test]
    fn test_gen_edition_jokers_can_be_negative() {
        use rand::SeedableRng;
        let mut rng = ChaCha8Rng::seed_from_u64(42);
        assert_eq!(gen_edition(400, &mut rng, true), Edition::Negative);
    }
}
