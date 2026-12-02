use crate::action::{Action, MoveDirection};
use crate::ante::Ante;
use crate::available::Available;
use crate::card::{card_display, Card, Edition, Enhancement, Seal, Suit, Value};
use crate::config::{Config, RngMode};
use crate::consumable::Consumable;
use crate::deck::Deck;
use crate::effect::{EffectRegistry, Effects, GameEvent, RuleFlag};
use crate::error::GameError;
use crate::hand::{HandRules, MadeHand, SelectHand};
use crate::joker::{joker_display, JokerEffects, JokerState, Jokers, Rarity, Stickers};
use crate::pack::{OpenPackState, Pack, PackCategory, PackContent, PackSize};
use crate::planet::{Planetarium, Planets};
use crate::rank::HandRank;
use crate::rng::{Backend, FastBackend, RealBackend, RngBackend};
use crate::score::{ScoreSource, ScoreStep, ScoreTrace};
use crate::shop::{apply_telescope, JokerOffer, PackOffer, Shop, ShopContext, VoucherOffer};
use crate::spectral::SpectralEffect;
use crate::stage::{Blind, BlindExt, End, Stage};
use crate::tag::{Tag, TagInstance};
use crate::tarot::{Tarot, TarotEffect};
use crate::voucher::{Voucher, Vouchers};

use balatro_types::BossBlind;
use rand::prelude::*;
use rand_chacha::ChaCha8Rng;
use std::collections::HashSet;
use std::fmt;
use strum::IntoEnumIterator;

#[cfg(feature = "serde")]
fn default_backend() -> Backend {
    Backend::Fast(FastBackend::new(ChaCha8Rng::from_entropy()))
}

fn default_reroll_cost() -> usize {
    5
}

fn default_glass_x_mult() -> f64 {
    2.0
}

fn default_true() -> bool {
    true
}

/// Clamp a scoring value to a non-negative `f64` without introducing NaN.
/// Positive infinity is deliberately preserved: it is the explicit
/// representation of a target or score beyond `f64`'s finite range.
#[inline]
fn sanitize_non_negative(value: f64) -> f64 {
    if value.is_nan() || value < 0.0 {
        0.0
    } else {
        value
    }
}

/// Final per-hand score. The client floors `chips * mult`; keep that exact
/// behavior without round-tripping through an integer. A zero operand wins
/// over infinity (0 * inf would otherwise be NaN), so a zero-chip hand still
/// scores zero even at an infinite target.
#[inline]
fn hand_score(chips: f64, mult: f64) -> f64 {
    if chips == 0.0 || mult == 0.0 {
        return 0.0;
    }
    let score = (chips * mult).floor();
    if score.is_nan() {
        0.0
    } else {
        score
    }
}

/// How probabilistic scoring effects resolve.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ProbMode {
    /// Roll the RNG as usual.
    #[default]
    Sampled,
    /// Record every probabilistic call site without consuming RNG.
    Count,
    /// Consume forced outcomes from `prob_script`.
    Scripted,
    /// Accumulate expected values for independent scoring probabilities.
    Expected,
}

/// Result of evaluating one hypothetical play without mutating the caller.
#[derive(Debug, Clone)]
pub struct ScoreEvaluation {
    /// Expected score across probabilistic effects (exact unless `exact` is
    /// false, in which case it is a Monte Carlo estimate).
    pub score: f64,
    /// Expected money gained during scoring, e.g. Business Card or Gold seals.
    pub money_delta: f64,
    pub min_score: f64,
    pub max_score: f64,
    /// Number of probabilistic scoring triggers encountered.
    pub triggers: usize,
    /// True for the deterministic case and for the exact branch enumeration.
    pub exact: bool,
    /// Joker state after the play (counters/selectors), for the next decision.
    pub jokers_after: Vec<Jokers>,
}

#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[derive(Debug, Clone)]
pub struct Game {
    pub config: Config,
    pub shop: Shop,
    pub planetarium: Planetarium,
    pub deck: Deck,
    pub available: Available,
    pub discarded: Vec<Card>,
    #[cfg_attr(feature = "serde", serde(default))]
    pub tags: Vec<TagInstance>,
    pub small_blind_tag: Tag,
    pub big_blind_tag: Tag,
    // Pending tag effects consumed when the next shop is generated (1.3b).
    // They are set here so the state is observable before shop entry.
    #[cfg_attr(feature = "serde", serde(default))]
    pub next_shop_forced_rarities: Vec<Rarity>,
    #[cfg_attr(feature = "serde", serde(default))]
    pub next_shop_free_initial: bool,
    #[cfg_attr(feature = "serde", serde(default))]
    pub next_shop_free_joker_editions: Vec<Edition>,
    #[cfg_attr(feature = "serde", serde(default))]
    pub next_shop_extra_vouchers: usize,
    /// Categories whose next packs are free: Standard/Charm/Meteor/Buffoon
    /// are the Mega variants, Ethereal is a normal Spectral pack.
    #[cfg_attr(feature = "serde", serde(default))]
    pub next_shop_free_packs: Vec<PackCategory>,
    /// D6 tag: rerolls in the next shop start at $0.
    #[cfg_attr(feature = "serde", serde(default))]
    pub next_shop_free_rerolls: bool,
    /// Coupon tag: Jokers and Consumables in the next shop's initial stock
    /// are free.
    #[cfg_attr(feature = "serde", serde(default))]
    pub next_shop_coupon: bool,
    /// Juggle tag: temporary hand-size bonus for exactly the next played
    /// round. Applied by `hand_size` while in a blind and cleared by
    /// `clear_blind`.
    #[cfg_attr(feature = "serde", serde(default))]
    pub next_round_hand_size_bonus: usize,
    /// Run-level unused-discard total for the Garbage tag. Updated when a
    /// blind round ends, before `clear_blind` resets the round counter.
    #[cfg_attr(feature = "serde", serde(default))]
    pub unused_discards: usize,
    /// Whether `unused_discards` came from a client that exposed
    /// `G.GAME.unused_discards`. Older payloads leave the counter at zero, so
    /// the differential harness only treats it as a hard field when observed.
    #[cfg_attr(feature = "serde", serde(default))]
    pub unused_discards_observed: bool,
    pub blind: Option<Blind>,
    /// The client's authoritative `G.GAME.blind_on_deck` at BLIND_SELECT.
    /// Imported observations keep it until the blind is selected or skipped;
    /// the simulator normally leaves it `None` and derives the next blind from
    /// `blind` instead.
    #[cfg_attr(feature = "serde", serde(default))]
    pub blind_on_deck: Option<Blind>,
    #[cfg_attr(feature = "serde", serde(default))]
    pub current_boss: Option<BossBlind>,
    pub stage: Stage,
    pub ante_start: Ante,
    pub ante_end: Ante,
    pub ante_current: Ante,
    pub action_history: Vec<Action>,
    pub round: usize,

    // vouchers redeemed this run, and the ante whose voucher offer
    // currently sits in the shop (the offer survives rerolls and every
    // shop visit of that ante, so it can't be regenerated per refresh)
    #[cfg_attr(feature = "serde", serde(default))]
    pub vouchers: Vouchers,
    #[cfg_attr(feature = "serde", serde(default))]
    pub(crate) voucher_ante: Option<Ante>,

    // jokers and their effects
    pub jokers: Vec<Jokers>,
    #[cfg_attr(feature = "serde", serde(skip))]
    pub effect_registry: EffectRegistry,

    // held consumables (planets, tarots, etc.)
    pub consumables: Vec<Consumable>,

    // playing
    pub plays: usize,
    #[cfg_attr(feature = "serde", serde(rename = "discards"))] // shouldn't access directly
    pub discards_remaining: usize,
    pub reward: usize,
    pub money: usize,

    // for scoring
    /// Current chips for the hand being scored. `f64` so endless-mode
    /// values do not saturate; see `Ante::base`.
    pub chips: f64,
    /// Current mult for the hand being scored, including any fractional
    /// part (e.g. X1.5 on 1 Mult gives 1.5). Kept as one `f64` instead of
    /// an integer plus a separate fraction.
    pub mult: f64,
    /// Multiplier applied by a Glass card when scored. Calibrated from the
    /// client's effect text because the value can differ between versions.
    #[cfg_attr(feature = "serde", serde(default = "default_glass_x_mult"))]
    pub glass_x_mult: f64,
    /// Running score for the current blind.
    pub score: f64,
    pub prob_mult: u32,
    /// Use the analytic expected-value path for independent scoring
    /// probabilities. Set false to force the bit-exact branch enumeration.
    #[cfg_attr(feature = "serde", serde(skip, default = "default_true"))]
    pub fast_prob_scoring: bool,
    /// Expected probabilistic money accumulated during `Expected` mode.
    #[cfg_attr(feature = "serde", serde(skip))]
    pub(crate) expected_money: f64,
    /// Set when a scoring call site has no expected-value implementation.
    #[cfg_attr(feature = "serde", serde(skip))]
    pub(crate) expected_unsupported: bool,
    /// Transient scoring mode; never persisted.
    #[cfg_attr(feature = "serde", serde(skip))]
    pub(crate) prob_mode: ProbMode,
    /// Probabilistic call sites recorded in `Count` mode.
    #[cfg_attr(feature = "serde", serde(skip))]
    pub(crate) prob_trace: Vec<(u32, u32)>,
    /// Forced outcomes consumed in `Scripted` mode.
    #[cfg_attr(feature = "serde", serde(skip))]
    pub(crate) prob_script: Vec<bool>,
    #[cfg_attr(feature = "serde", serde(skip))]
    pub(crate) prob_script_pos: usize,
    /// Uniform integer ranges sampled in `Count` mode.
    #[cfg_attr(feature = "serde", serde(skip))]
    pub(crate) range_trace: Vec<(f64, f64)>,
    /// Forced range values for exact min/EV/max passes.
    #[cfg_attr(feature = "serde", serde(skip))]
    pub(crate) range_script: Vec<f64>,
    #[cfg_attr(feature = "serde", serde(skip))]
    pub(crate) range_script_pos: usize,
    /// When set, `required_score` returns this instead of deriving the target
    /// from the ante table. Used when mirroring a live game, where the client
    /// is the authority on the current blind's target.
    #[cfg_attr(feature = "serde", serde(default))]
    pub required_score_override: Option<f64>,

    // shared game-level history some jokers key off (RideTheBus, Obelisk, etc)
    #[cfg_attr(feature = "serde", serde(default))]
    pub(crate) hand_ranks_played_this_round: HashSet<HandRank>,
    /// The Eye's own played-type set. Distinct from the global
    /// `played_this_round` counters when a boss was rerolled mid-round.
    #[cfg_attr(feature = "serde", serde(default))]
    pub(crate) eye_hands: Option<HashSet<HandRank>>,
    /// Most recent hand rank scored this round, for repeat-aware planning.
    #[cfg_attr(feature = "serde", serde(default))]
    pub(crate) last_hand_rank: Option<HandRank>,
    #[cfg_attr(feature = "serde", serde(default))]
    pub(crate) consecutive_hands_without_face_card: usize,
    #[cfg_attr(feature = "serde", serde(default))]
    pub(crate) consecutive_hands_not_most_played_type: usize,
    // run total of cards discarded (Discard action only), never reset.
    #[cfg_attr(feature = "serde", serde(default))]
    pub(crate) total_cards_discarded: usize,
    // set when Luchador is sold, disables the current Boss Blind's effect
    #[cfg_attr(feature = "serde", serde(default))]
    pub(crate) boss_disabled_by_luchador: bool,
    // set when a Joker is sold with Verdant Leaf active (or another sale-based
    // Boss Blind disable), without claiming Luchador was the cause.
    #[cfg_attr(feature = "serde", serde(default))]
    pub(crate) boss_disabled_by_sale: bool,
    // set when a boss's ability actually triggered (Matador's trigger condition).
    #[cfg_attr(feature = "serde", serde(default))]
    pub(crate) boss_triggered_this_hand: bool,
    /// The Mouth locks the round to the first hand type played. `None` until
    /// the first play; afterwards any other type scores nothing.
    #[cfg_attr(feature = "serde", serde(default))]
    pub mouth_only_hand: Option<HandRank>,
    /// The Ox's target: the most-played hand snapshot taken when the Boss
    /// blind was selected, before this round's hands are played.
    #[cfg_attr(feature = "serde", serde(default))]
    pub boss_start_most_played_hand: Option<HandRank>,
    /// Cards explicitly debuffed by the client (The Pillar's previously
    /// played cards, modded bosses, etc.), keyed by card id.
    #[cfg_attr(feature = "serde", serde(default))]
    pub(crate) debuffed_cards: HashSet<usize>,
    /// Jokers explicitly disabled by the client (Crimson Heart's chosen
    /// Joker, modded bosses, etc.), keyed by instance id. The Joker stays in
    /// the lineup so position-based copies and sell values still work; only
    /// its abilities are inert.
    #[cfg_attr(feature = "serde", serde(default))]
    pub(crate) debuffed_jokers: HashSet<usize>,
    /// Card ids played during the current ante across Small/Big/Boss.
    /// Scaffolding for The Pillar; populated unconditionally.
    #[cfg_attr(feature = "serde", serde(default))]
    pub(crate) played_this_ante: HashSet<usize>,
    /// Card id forced to stay selected each hand (Cerulean Bell).
    #[cfg_attr(feature = "serde", serde(default))]
    pub forced_card_id: Option<usize>,
    /// Card ids whose identities are hidden from the player (face-down hand,
    /// draw pile, or discard pile). Keyed by id so flags survive dealing,
    /// drawing, and sorting.
    #[cfg_attr(feature = "serde", serde(default))]
    pub(crate) hidden_cards: HashSet<usize>,
    /// Joker instance ids whose identities are hidden (face-down lineup).
    #[cfg_attr(feature = "serde", serde(default))]
    pub(crate) hidden_jokers: HashSet<usize>,

    // --- Run statistics / lifecycle tracking ---
    #[cfg_attr(feature = "serde", serde(default))]
    pub total_hands_played: usize,
    #[cfg_attr(feature = "serde", serde(default))]
    pub hands_played_this_round: usize,
    #[cfg_attr(feature = "serde", serde(default))]
    pub skips: usize,
    #[cfg_attr(feature = "serde", serde(default))]
    pub rerolls_this_shop: usize,
    #[cfg_attr(feature = "serde", serde(default))]
    pub packs_skipped: usize,
    #[cfg_attr(feature = "serde", serde(default))]
    pub cards_sold: usize,
    #[cfg_attr(feature = "serde", serde(default))]
    pub jokers_sold: usize,
    #[cfg_attr(feature = "serde", serde(default))]
    pub cards_added: usize,
    #[cfg_attr(feature = "serde", serde(default))]
    pub cards_destroyed: usize,
    #[cfg_attr(feature = "serde", serde(default))]
    pub bosses_defeated: usize,
    #[cfg_attr(feature = "serde", serde(default))]
    pub tarots_used: usize,
    #[cfg_attr(feature = "serde", serde(default))]
    pub planets_used: HashSet<Planets>,
    #[cfg_attr(feature = "serde", serde(default))]
    pub consumable_sell_bonus: usize,
    /// Temporary draw adjustment for DNA/Sixth Sense (never persisted).
    #[cfg_attr(feature = "serde", serde(skip))]
    pub(crate) draw_adjust: isize,
    /// Debt carried with Credit Card (money itself stays non-negative).
    #[cfg_attr(feature = "serde", serde(default))]
    pub debt: usize,
    /// Consumables copied by Perkeo; they do not use a consumable slot.
    #[cfg_attr(feature = "serde", serde(default))]
    pub negative_consumables: Vec<Consumable>,
    /// Free rerolls remaining in the current shop (Chaos).
    #[cfg_attr(feature = "serde", serde(default))]
    pub free_rerolls: usize,
    /// Event dispatch state: nested emits are queued so handlers never
    /// re-lock their own mutex.
    #[cfg_attr(feature = "serde", serde(skip))]
    pub(crate) emitting: bool,
    #[cfg_attr(feature = "serde", serde(skip))]
    pub(crate) event_queue: Vec<GameEvent>,
    /// First face card scored this hand (for Photograph).
    #[cfg_attr(feature = "serde", serde(skip))]
    pub(crate) first_face_id: Option<usize>,

    pub last_consumable_used: Option<Consumable>,
    #[cfg_attr(feature = "serde", serde(default))]
    pub last_score: f64,
    #[cfg_attr(feature = "serde", serde(default = "default_reroll_cost"))]
    pub reroll_cost: usize,

    #[cfg_attr(feature = "serde", serde(default))]
    pub seed: u64,
    #[cfg_attr(feature = "serde", serde(default))]
    pub seed_str: Option<String>,
    // The one source of randomness for everything. shop/pack generation,
    // deck shuffling, prob_roll, tag draws, seal-triggered consumables,
    // discard-selector rolls, etc.
    #[cfg_attr(feature = "serde", serde(default = "default_backend"))]
    pub(crate) backend: Backend,
    // track stage so we can come back to it after temp tarot stage
    pub(crate) tarot_prev_stage: Option<Stage>,
    // track stage so we can come back to it after temp spectral stage
    pub(crate) spectral_prev_stage: Option<Stage>,

    // open pack state (set when a pack is purchased and being opened)
    #[cfg_attr(feature = "serde", serde(default))]
    pub open_pack: Option<OpenPackState>,
}

/// Actions the live bot can take, replayable against the simulator for
/// differential state comparison.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LiveAction {
    SelectNextBlind,
    Play(Vec<usize>),
    Discard(Vec<usize>),
    CashOut,
    NextRound,
    SellJoker(usize),
    UseConsumable(usize),
    Reroll,
    SkipPack,
}

impl Game {
    pub fn new(config: Config) -> Self {
        let ante_start = Ante::try_from(config.ante_start).unwrap_or(Ante::One);
        let (seed, seed_str) = match (config.seed_str.clone(), config.seed) {
            (Some(s), _) => {
                let u = crate::seed_from_str(&s);
                (u, Some(s))
            }
            (None, Some(u)) => (u, None),
            (None, None) => {
                let u: u64 = thread_rng().gen();
                (u, None)
            }
        };
        // We always need a fast backend (for now)
        // TODO: until real can do everything
        let fast = FastBackend::new(ChaCha8Rng::seed_from_u64(seed));
        let backend = match config.rng_mode {
            RngMode::Fast => Backend::Fast(fast),
            RngMode::Real => {
                // Real mode needs a Balatro-format seed *string*; fall back
                // to the numeric seed's decimal representation if only
                // `config.seed` (no `seed_str`) was given.
                let seed_string = seed_str.clone().unwrap_or_else(|| seed.to_string());
                Backend::Real(RealBackend::new(&seed_string, fast))
            }
        };
        let mut game = Self {
            shop: Shop::new(),
            planetarium: Planetarium::new(),
            deck: Deck::default(),
            available: Available::default(),
            discarded: Vec::new(),
            tags: Vec::new(),
            small_blind_tag: Tag::Uncommon,
            big_blind_tag: Tag::Uncommon,
            next_shop_forced_rarities: Vec::new(),
            next_shop_free_initial: false,
            next_shop_free_joker_editions: Vec::new(),
            next_shop_extra_vouchers: 0,
            next_shop_free_packs: Vec::new(),
            next_shop_free_rerolls: false,
            next_shop_coupon: false,
            next_round_hand_size_bonus: 0,
            unused_discards: 0,
            unused_discards_observed: false,
            action_history: Vec::new(),
            vouchers: Vouchers::new(),
            voucher_ante: None,
            jokers: Vec::new(),
            effect_registry: EffectRegistry::new(),
            consumables: Vec::new(),
            blind: None,
            blind_on_deck: None,
            current_boss: None,
            stage: Stage::PreBlind(),
            ante_start,
            ante_end: Ante::try_from(config.ante_end).unwrap_or(Ante::Eight),
            ante_current: ante_start,
            round: config.round_start,
            plays: config.plays,
            discards_remaining: config.discards,
            reward: config.reward_base,
            money: config.money_start,
            chips: config.base_chips,
            mult: config.base_mult,
            glass_x_mult: default_glass_x_mult(),
            score: config.base_score,
            prob_mult: 1,
            fast_prob_scoring: true,
            expected_money: 0.0,
            expected_unsupported: false,
            prob_mode: ProbMode::Sampled,
            prob_trace: Vec::new(),
            prob_script: Vec::new(),
            prob_script_pos: 0,
            range_trace: Vec::new(),
            range_script: Vec::new(),
            range_script_pos: 0,
            required_score_override: None,
            hand_ranks_played_this_round: HashSet::new(),
            eye_hands: None,
            last_hand_rank: None,
            consecutive_hands_without_face_card: 0,
            consecutive_hands_not_most_played_type: 0,
            total_cards_discarded: 0,
            boss_disabled_by_luchador: false,
            boss_disabled_by_sale: false,
            boss_triggered_this_hand: false,
            mouth_only_hand: None,
            boss_start_most_played_hand: None,
            debuffed_cards: HashSet::new(),
            debuffed_jokers: HashSet::new(),
            played_this_ante: HashSet::new(),
            forced_card_id: None,
            hidden_cards: HashSet::new(),
            hidden_jokers: HashSet::new(),
            total_hands_played: 0,
            hands_played_this_round: 0,
            skips: 0,
            rerolls_this_shop: 0,
            packs_skipped: 0,
            cards_sold: 0,
            jokers_sold: 0,
            cards_added: 0,
            cards_destroyed: 0,
            bosses_defeated: 0,
            tarots_used: 0,
            planets_used: HashSet::new(),
            consumable_sell_bonus: 0,
            draw_adjust: 0,
            debt: 0,
            negative_consumables: Vec::new(),
            free_rerolls: 0,
            emitting: false,
            event_queue: Vec::new(),
            first_face_id: None,
            last_consumable_used: None,
            last_score: 0.0,
            reroll_cost: default_reroll_cost(),
            tarot_prev_stage: None,
            spectral_prev_stage: None,
            open_pack: None,
            seed,
            seed_str,
            backend,
            config,
        };
        game.draw_ante_tags();
        game.draw_ante_boss();
        game
    }

    pub fn start(&mut self) {
        self.stage = Stage::PreBlind();
    }

    pub fn result(&self) -> Option<End> {
        match self.stage {
            Stage::End(end) => Some(end),
            _ => None,
        }
    }

    pub fn is_over(&self) -> bool {
        self.result().is_some()
    }

    // --- voucher-adjusted limits ---
    //
    // Vouchers are never applied to `Config` in place; every limit below
    // is `Config`'s baseline plus what the redeemed set implies. Derived
    // rather than mutated so the effects survive save/load and can't be
    // double-applied. (`config.joker_slots` is the exception, mutated by
    // Negative-edition jokers, which predates vouchers.)

    /// Hand size dealt each round — Paint Brush / Palette raise the
    /// baseline; Manacle (while active) then subtracts one from that.
    /// Hand-size delta from owned jokers. `config.available` is the base
    /// value; keep this in sync with the live-state parser.
    pub fn joker_hand_delta(&self) -> isize {
        let mut delta = 0isize;
        for joker in &self.jokers {
            if self.is_joker_debuffed(joker.instance_id()) {
                continue;
            }
            match joker {
                Jokers::Juggler(_) => delta += 1,
                Jokers::Troubadour(_) => delta += 2,
                Jokers::Stuntman(_) => delta -= 2,
                Jokers::MerryAndy(_) => delta -= 1,
                Jokers::TurtleBean(_) => delta += joker.state().counter as isize,
                _ => {}
            }
        }
        delta
    }

    pub fn joker_play_delta(&self) -> isize {
        -(self
            .jokers
            .iter()
            .filter(|j| {
                matches!(j, Jokers::Troubadour(_)) && !self.is_joker_debuffed(j.instance_id())
            })
            .count() as isize)
    }

    pub fn joker_discard_delta(&self) -> isize {
        let mut delta = 0isize;
        for joker in &self.jokers {
            if self.is_joker_debuffed(joker.instance_id()) {
                continue;
            }
            match joker {
                Jokers::Drunkard(_) => delta += 1,
                Jokers::MerryAndy(_) => delta += 3,
                _ => {}
            }
        }
        delta
    }

    pub fn hand_size(&self) -> usize {
        let base = Self::apply_delta(
            self.config.available,
            self.vouchers.hand_size_bonus() as isize + self.joker_hand_delta(),
        )
        .min(self.config.available_max);
        let base = if self.active_boss() == Some(BossBlind::Manacle) {
            base.saturating_sub(1)
        } else {
            base
        };
        // Juggle is a one-round bonus. It only takes effect while a blind is
        // being played and `clear_blind` removes it at the end of that round.
        if self.stage.is_blind() {
            base + self.next_round_hand_size_bonus
        } else {
            base
        }
    }

    /// Joker slots — Antimatter adds one on top of any Negative-edition
    /// jokers already counted in `config.joker_slots`.
    pub fn joker_slots(&self) -> usize {
        (self.config.joker_slots + self.vouchers.joker_slot_bonus())
            .min(self.config.joker_slots_max)
    }

    /// Consumable slots — Crystal Ball adds one.
    pub fn consumable_slots(&self) -> usize {
        self.config.consumable_slots + self.vouchers.consumable_slot_bonus()
    }

    /// Hands per round — Grabber/Nacho Tong add, Hieroglyph subtracts.
    /// Never drops below one; a run with no hands is unplayable.
    pub fn plays_per_round(&self) -> usize {
        Self::apply_delta(
            self.config.plays,
            self.vouchers.hands_delta() + self.joker_play_delta(),
        )
        .max(1)
    }

    /// Discards per round — Wasteful/Recyclomancy add, Petroglyph
    /// subtracts. May legitimately reach zero.
    pub fn discards_per_round(&self) -> usize {
        Self::apply_delta(
            self.config.discards,
            self.vouchers.discards_delta() + self.joker_discard_delta(),
        )
    }

    /// Interest cap at cash out — Seed Money / Money Tree raise it.
    pub fn interest_max(&self) -> usize {
        self.config.interest_max + self.vouchers.interest_cap_bonus()
    }

    /// What the next reroll in a fresh shop costs, before the per-reroll
    /// escalation. Reroll Surplus / Reroll Glut take $2 off each.
    pub fn base_reroll_cost(&self) -> usize {
        default_reroll_cost().saturating_sub(self.vouchers.reroll_discount())
    }

    /// Price of a shop item after Clearance Sale / Liquidation. Vouchers
    /// themselves are never discounted.
    pub fn price(&self, cost: usize) -> usize {
        self.vouchers.discounted(cost)
    }

    fn apply_delta(base: usize, delta: isize) -> usize {
        if delta >= 0 {
            base + delta as usize
        } else {
            base.saturating_sub(delta.unsigned_abs())
        }
    }

    /// Bundles what shop generation reads off the game. Borrowing rules
    /// mean callers clone the pieces first, then pass them in — see
    /// `cashout`.
    fn shop_context<'a>(
        &self,
        planetarium: &'a Planetarium,
        held_consumables: &'a [Consumable],
        held_jokers: &'a [Jokers],
        vouchers: &'a Vouchers,
    ) -> ShopContext<'a> {
        ShopContext {
            planetarium,
            held_consumables,
            held_jokers,
            vouchers,
            prob_mult: self.prob_mult,
            ante: self.ante_current.as_i32(),
            most_played: self.most_played_hand_rank(),
        }
    }

    // Fires when the round that just ended cleared the blind, before played
    // cards are swapped out and replacements drawn in. `self.available` still
    // reflects what was actually held in hand at the moment the round ended.
    fn handle_round_end(&mut self) {
        for e in self.effect_registry.on_round_end.clone() {
            if let Effects::OnRoundEnd(f) = e {
                f.lock().unwrap()(self)
            }
        }

        self.emit(GameEvent::RoundEnd);

        let planetarium = self.planetarium.clone();
        for card in self.available.not_selected() {
            // Debuffed held cards neither pay Gold nor create Planets.
            if self.is_card_debuffed(&card) {
                continue;
            }
            let triggers = self.trigger_count_held(&card);
            // Gold cards pay only when held at the end of the round.
            if card.enhancement == Some(Enhancement::Gold) {
                self.money += 3 * triggers;
            }
            if card.seal == Some(Seal::Blue) {
                for _ in 0..triggers {
                    if self.consumables.len() >= self.consumable_slots() {
                        break;
                    }
                    let planet = self.backend.roll_random_planet(&planetarium, &[]);
                    self.consumables.push(planet);
                }
            }
        }
    }

    pub(crate) fn clear_blind(&mut self) {
        // The Garbage tag pays for discards left unused across the whole run.
        // The round's remaining discards are still live here; `clear_blind`
        // is what resets them, so settle the run counter first.
        self.unused_discards += self.discards_remaining;
        self.next_round_hand_size_bonus = 0;
        self.score = self.config.base_score;
        self.plays = self.plays_per_round();
        self.discards_remaining = self.discards_per_round();
        self.hand_ranks_played_this_round.clear();
        self.eye_hands = None;
        self.last_hand_rank = None;
        self.hands_played_this_round = 0;
        self.boss_disabled_by_luchador = false;
        self.boss_disabled_by_sale = false;
        self.boss_start_most_played_hand = None;
        self.forced_card_id = None;
        self.mouth_only_hand = None;
        // Hidden flags are observation state for the round being cleared.
        self.hidden_cards.clear();
        self.reveal_hidden_jokers();
        self.set_debuffed_jokers(HashSet::new());
        self.deck.append(&mut self.discarded);
        self.deck.extend(self.available.cards());
        self.available.empty();
        self.backend.shuffle_deck(&mut self.deck);
        self.roll_discard_selectors();
    }

    /// The next blind the run will enter.
    ///
    /// `blind_on_deck` is authoritative when the client exposes it at
    /// BLIND_SELECT (the current blind is already cleared there, so `blind`
    /// alone would answer `Small` for every later blind). Otherwise the
    /// simulator derives it from the current blind.
    pub fn next_blind(&self) -> Blind {
        if matches!(self.stage, Stage::PreBlind()) {
            if let Some(blind) = self.blind_on_deck {
                return blind;
            }
        }
        self.blind.map(|blind| blind.next()).unwrap_or(Blind::Small)
    }

    /// The boss currently in effect, or `None` if we're not in the middle of
    /// that boss's own round, or its effect is disabled (Chicot held, or
    /// Luchador sold this Boss Blind).
    pub fn active_boss(&self) -> Option<BossBlind> {
        if self.blind != Some(Blind::Boss) {
            return None;
        }
        // Check Chicot against the raw set, not `is_joker_debuffed`: that
        // helper asks whether the boss is active, so using it here would
        // recurse. A debuffed Chicot is only meaningful while Crimson Heart
        // is the active boss.
        if self.jokers.iter().any(|j| {
            matches!(j, Jokers::Chicot(_))
                && !(self.current_boss == Some(BossBlind::CrimsonHeart)
                    && self.debuffed_jokers.contains(&j.instance_id()))
        }) {
            return None;
        }
        if self.boss_disabled_by_luchador || self.boss_disabled_by_sale {
            return None;
        }
        self.current_boss
    }

    /// Whether the active boss debuffs this hand type. The Mouth locks the
    /// round to one type; The Eye forbids repeating any type already played.
    pub fn hand_debuffs(&self, rank: HandRank) -> bool {
        let rank = rank.scoring_rank();
        match self.active_boss() {
            Some(BossBlind::Mouth) => self
                .mouth_only_hand
                .is_some_and(|only| only.scoring_rank() != rank),
            Some(BossBlind::Eye) => self
                .eye_hands
                .as_ref()
                .unwrap_or(&self.hand_ranks_played_this_round)
                .contains(&rank),
            _ => false,
        }
    }

    /// Discards actually usable right now
    pub fn discards(&self) -> usize {
        if self.active_boss() == Some(BossBlind::Water) {
            0
        } else {
            self.discards_remaining
        }
    }

    // Castle/MailInRebate lock onto a fresh random suit/rank each round
    // ("changes every round") - unconditional, overwrites whatever was
    // already there.
    fn roll_discard_selectors(&mut self) {
        for j in self.jokers.iter_mut() {
            self.backend.roll_discard_selector(j);
        }
    }

    /// Whether a card drawn into the hand stays face-down (`Blind:stay_flipped`
    /// in `blind.lua`). Only hand draws are affected; cards already face-down
    /// in the deck or discard pile are outside this model.
    fn stay_flipped(&mut self, card: &Card) -> bool {
        let Some(boss) = self.active_boss() else {
            return false;
        };
        match boss {
            // Client rolls `pseudorandom(pseudoseed('wheel')) < normal/7`.
            // The backend roll is distributionally equivalent and lets
            // `prob_mult`/Oops All 6s follow the existing probability model.
            BossBlind::Wheel => self.prob_roll(1, 7),
            // The sim has no `discards_used`, so derive it from the round's
            // starting allowance. The Hook does not spend discards and The
            // Water zeroes them; neither shares a round with The House.
            BossBlind::House => {
                let used = self
                    .discards_per_round()
                    .saturating_sub(self.discards_remaining);
                self.hands_played_this_round == 0 && used == 0
            }
            BossBlind::Mark => self.is_face_card(card),
            // `Blind:press_play` sets `prepped` for The Fish; the client clears
            // it on the next draw-to-hand, so this approximates the post-play
            // replacement draw (and also hides discards after a play).
            BossBlind::Fish => self.hands_played_this_round > 0,
            _ => false,
        }
    }

    // draw from deck to available
    fn draw(&mut self, count: usize) {
        // Normal draws never exceed hand size. Serpent explicitly forces
        // three cards after every play/discard, even above the limit.
        let limit = if self.active_boss() == Some(BossBlind::Serpent) {
            usize::MAX
        } else {
            self.hand_size()
        };
        let room = limit.saturating_sub(self.available.cards().len());
        let drawn = self.deck.draw(count.min(room));
        // Entering the hand flips a card face-up unless the boss makes it stay
        // flipped. This also drops the face-down flag the live import gives
        // every deck card, so only boss-hidden hand cards remain flagged.
        let flips: Vec<(usize, bool)> = drawn
            .iter()
            .map(|card| (card.id, self.stay_flipped(card)))
            .collect();
        for (id, stay_flipped) in flips {
            if stay_flipped {
                self.hide_card(id);
            } else {
                self.reveal_card(id);
            }
        }
        self.available.extend(drawn);
        // Crimson Heart re-rolls on every draw-to-hand (deal, play replacement,
        // discard replacement, and draw effects), not just after a play.
        self.reroll_boss_hand_debuff();
        self.ensure_forced_selection();
    }

    /// Vanilla Balatro does not reshuffle the discard pile mid-round. If the
    /// hand is empty and the draw pile is empty while the blind is still
    /// unmet, the run is over.
    fn check_out_of_cards(&mut self) {
        if self.stage.is_blind()
            && self.available.cards().is_empty()
            && self.score < self.required_score()
        {
            self.stage = Stage::End(End::Lose);
        }
    }

    // shuffle and deal new cards to available
    pub(crate) fn deal(&mut self) {
        // add discarded back to deck, emptying in process
        self.deck.append(&mut self.discarded);
        // add available back to deck and empty
        self.deck.extend(self.available.cards());
        self.available.empty();
        self.backend.shuffle_deck(&mut self.deck);
        self.draw(self.hand_size());
    }

    /// Reshuffles discarded/held cards back into the deck and redraws a
    /// fresh hand, regardless of stage. Just a helper.
    pub fn redeal(&mut self) {
        self.deal();
    }

    pub(crate) fn select_card(&mut self, card: Card) -> Result<(), GameError> {
        if self.available.selected().len() >= self.config.selected_max {
            return Err(GameError::InvalidSelectCard);
        }
        self.available.select_card(card)
    }

    pub(crate) fn move_card(
        &mut self,
        direction: MoveDirection,
        card: Card,
    ) -> Result<(), GameError> {
        self.available.move_card(direction, card)
    }

    pub(crate) fn play_selected(&mut self) -> Result<(), GameError> {
        if self.plays == 0 {
            return Err(GameError::NoRemainingPlays);
        }
        if let Some(forced) = self.forced_card_id {
            if self.available.cards().iter().any(|card| card.id == forced)
                && !self
                    .available
                    .selected()
                    .iter()
                    .any(|card| card.id == forced)
            {
                return Err(GameError::InvalidAction);
            }
        }
        self.plays -= 1;
        let first_hand = self.hands_played_this_round == 0;
        let selected = SelectHand::new(self.available.selected());
        let best = selected.best_hand_with_rules(self.hand_rules())?;
        if self.active_boss() == Some(BossBlind::Mouth) && self.mouth_only_hand.is_none() {
            self.mouth_only_hand = Some(best.rank.scoring_rank());
        }
        let scored = best.clone();
        let score = self.calc_score(best);
        // Track every card played this ante for The Pillar, independent of
        // whether that boss is currently active. Record after scoring so the
        // current hand is not debuffed by its own play.
        for card in &scored.all {
            self.played_this_ante.insert(card.id);
        }
        self.total_hands_played += 1;
        self.hands_played_this_round += 1;
        self.emit(GameEvent::HandPlayed {
            rank: scored.rank,
            played: scored.all.clone(),
            scored: scored.scored_cards(self.has_splash()),
            first: first_hand,
        });
        let clear_blind = self.handle_score(score)?;
        // must run before the discard/redraw below: self.available still reflects
        // the cards actually held when the round ended, not their replacements.
        if clear_blind {
            self.handle_round_end();
        }
        // Played cards flip face-up as they leave the hand.
        for card in &scored.all {
            self.reveal_card(card.id);
        }
        self.discarded.extend(self.available.selected());
        self.available.remove_selected();
        // The client refills to the hand limit after a hand resolves. This
        // also restores any cards a boss discarded before scoring.
        let mut n = if self.active_boss() == Some(BossBlind::Serpent) {
            3
        } else {
            self.hand_size()
                .saturating_sub(self.available.cards().len())
        };
        n = (n as isize + self.draw_adjust).max(0) as usize;
        self.draw_adjust = 0;
        self.draw(n);
        self.check_out_of_cards();
        for card in scored.scored_cards(self.has_splash()) {
            if card.enhancement == Some(Enhancement::Glass) && self.prob_roll(1, 4) {
                self.destroy_card(card.id);
            }
        }
        if clear_blind {
            self.clear_blind();
        }
        Ok(())
    }

    // discard selected cards from available and draw equal number back to available
    pub(crate) fn discard_selected(&mut self) -> Result<(), GameError> {
        let discarded = self.available.selected();
        self.discard_cards(discarded, true, true)
    }

    /// Move `cards` to the discard pile and resolve every discard trigger.
    ///
    /// Normal discards (`spend_discard`) require and consume a discard. Boss
    /// discards such as The Hook skip that accounting but otherwise behave
    /// like a discard: purple seals fire, `OnDiscard` effects run, destroyed
    /// cards are not replaced, and replacements are drawn.
    fn discard_cards(
        &mut self,
        cards: Vec<Card>,
        spend_discard: bool,
        draw_replacements: bool,
    ) -> Result<(), GameError> {
        if spend_discard {
            if self.discards() == 0 {
                return Err(GameError::NoRemainingDiscards);
            }
            self.discards_remaining -= 1;
        }
        self.discarded.extend(cards.iter().copied());
        // Discarded cards (including The Hook's and other boss discards) flip
        // face-up as they leave the hand.
        for card in &cards {
            self.reveal_card(card.id);
        }
        self.total_cards_discarded += cards.len();
        let ids: Vec<usize> = cards.iter().map(|card| card.id).collect();
        let removed = self.available.remove_cards(&ids);

        // Check for purple seals
        for card in &cards {
            if card.seal == Some(Seal::Purple) && self.consumables.len() < self.consumable_slots() {
                let excl: Vec<Tarot> = self
                    .consumables
                    .iter()
                    .filter_map(|c| match c {
                        Consumable::Tarot(t) => Some(*t),
                        _ => None,
                    })
                    .collect();
                let tarot = self.backend.roll_random_tarot(&excl);
                self.consumables.push(tarot);
            }
        }

        let rank = SelectHand::new(cards.clone())
            .best_hand_with_rules(self.hand_rules())
            .map(|made| made.rank)
            .unwrap_or(HandRank::HighCard);
        let first_discard = self.discards_remaining + 1 == self.discards_per_round();
        let hand = MadeHand {
            hand: SelectHand::new(cards.clone()),
            rank,
            all: cards.clone(),
        };
        // Discard effects run before the replacement draw: a destroyed
        // discarded card (Trading Card) is not replaced in the client.
        let destroyed_before = self.cards_destroyed;
        for e in self.effect_registry.on_discard.clone() {
            if let Effects::OnDiscard(f) = e {
                f.lock().unwrap()(self, hand.clone())
            }
        }
        let destroyed = self.cards_destroyed.saturating_sub(destroyed_before);
        let mut n = if self.active_boss() == Some(BossBlind::Serpent) {
            3
        } else {
            removed
        };
        n = n.saturating_sub(destroyed);
        if draw_replacements {
            self.draw(n);
            self.check_out_of_cards();
        }
        self.emit(GameEvent::Discard {
            rank,
            discarded: cards,
            first: first_discard,
        });
        Ok(())
    }

    /// The Hook discards up to two random held cards before each hand is
    /// scored. Like the client (`hook = true`), this does not spend a discard.
    ///
    /// The client uses `pseudoseed('hook')`; this uses the backend RNG, so the
    /// chosen cards are distributionally correct but not seed-exact. Repeated
    /// `calc_score_pure` calls are deterministic because the backend RNG is
    /// cloned with the game.
    fn apply_hook_discard(&mut self) {
        if self.active_boss() != Some(BossBlind::Hook) {
            return;
        }
        self.boss_triggered_this_hand = true;
        let mut candidates = self.available.not_selected();
        let mut cards = Vec::new();
        while cards.len() < 2 && !candidates.is_empty() {
            let card = self.backend.pick_random_card(candidates.clone());
            candidates.retain(|candidate| candidate.id != card.id);
            cards.push(card);
        }
        if cards.is_empty() {
            return;
        }
        // The client leaves the hand short during scoring and refills after
        // the hand resolves, so held-card effects see the reduced hand.
        let _ = self.discard_cards(cards, false, false);
    }

    pub(crate) fn destroy_card(&mut self, id: usize) {
        let destroyed = self
            .available
            .cards()
            .into_iter()
            .chain(self.deck.cards())
            .chain(self.discarded.iter().copied())
            .find(|card| card.id == id);
        self.available.remove_by_id(id);
        self.deck.remove_by_id(id);
        self.discarded.retain(|c| c.id != id);
        if let Some(card) = destroyed {
            self.cards_destroyed += 1;
            self.emit(GameEvent::CardDestroyed(card));
        }
    }

    pub(crate) fn mutate_card<F: Fn(&mut Card) + Copy>(&mut self, id: usize, f: F) {
        self.available.mutate_card(id, f);
        self.deck.mutate_card(id, f);
    }

    pub(crate) fn joker_state_mut(&mut self, id: usize) -> Option<&mut JokerState> {
        self.jokers
            .iter_mut()
            .find(|j| j.instance_id() == id)
            .map(|j| j.state_mut())
    }

    /// Fire a lifecycle event at every joker subscribed to `OnEvent`.
    ///
    /// Events raised while a handler is running are queued and delivered
    /// afterwards; otherwise a nested event would deadlock on the handler's
    /// own mutex.
    pub(crate) fn emit(&mut self, event: GameEvent) {
        self.event_queue.push(event);
        if self.emitting {
            return;
        }
        self.emitting = true;
        while !self.event_queue.is_empty() {
            let event = self.event_queue.remove(0);
            for e in self.effect_registry.on_event.clone() {
                if let Effects::OnEvent(f) = e {
                    f.lock().unwrap()(self, event.clone());
                }
            }
        }
        self.emitting = false;
    }

    pub fn register_jokers(&mut self) {
        // Amber Acorn stops hiding Jokers as soon as the boss is disabled
        // (Chicot held, Luchador sold, a sale). The client flips them face-up
        // on `Blind:disable` and keeps the shuffled order. Scope the check to
        // Amber so generic hidden-Joker flags from other sources survive.
        if self.current_boss == Some(BossBlind::AmberAcorn)
            && !self.hidden_jokers.is_empty()
            && self.active_boss() != Some(BossBlind::AmberAcorn)
        {
            self.reveal_hidden_jokers();
        }
        let jokers = self.jokers.clone();
        self.effect_registry.register_jokers(jokers, &self.clone());
        self.backend.set_showman(self.has_showman());
    }

    /// Add a playing card to the deck and notify deck-growth jokers.
    pub(crate) fn add_card_to_deck(&mut self, card: Card) {
        self.deck.push(card);
        self.cards_added += 1;
        self.emit(GameEvent::CardAdded(card));
    }

    /// Remove a joker from the lineup and refresh cached effects.
    pub(crate) fn destroy_joker_at(&mut self, idx: usize) -> Option<Jokers> {
        if idx >= self.jokers.len() {
            return None;
        }
        let joker = self.jokers.remove(idx);
        self.register_jokers();
        Some(joker)
    }

    pub(crate) fn add_owned_joker(&mut self, joker: Jokers) -> bool {
        if self.jokers.len() >= self.joker_slots() {
            return false;
        }
        self.jokers.push(joker);
        self.register_jokers();
        true
    }

    pub(crate) fn add_random_tarot(&mut self) {
        if self.consumables.len() >= self.consumable_slots() {
            return;
        }
        let excl: Vec<Tarot> = self
            .consumables
            .iter()
            .filter_map(|c| match c {
                Consumable::Tarot(t) => Some(*t),
                _ => None,
            })
            .collect();
        let tarot = self.backend.roll_random_tarot(&excl);
        self.consumables.push(tarot);
    }

    pub(crate) fn add_random_spectral(&mut self) {
        if self.consumables.len() >= self.consumable_slots() {
            return;
        }
        let spectral = self.backend.roll_random_spectral();
        self.consumables.push(Consumable::Spectral(spectral));
    }

    pub(crate) fn is_face_card(&self, card: &Card) -> bool {
        card.is_face_card()
            || self
                .effect_registry
                .rule_flags
                .contains(&RuleFlag::AllCardsAreFace)
    }

    pub(crate) fn is_even(&self, card: &Card) -> bool {
        card.is_even_impl(self.is_face_card(card))
    }

    pub(crate) fn is_odd(&self, card: &Card) -> bool {
        card.is_odd_impl(self.is_face_card(card))
    }

    /// Whether the active boss (if any) currently debuffs card
    /// Most recent hand rank scored this round.
    pub fn last_hand_rank(&self) -> Option<HandRank> {
        self.last_hand_rank
    }

    /// Hand types already played this round (normalized for Royal Flush).
    pub fn hand_ranks_played_this_round(&self) -> &HashSet<HandRank> {
        &self.hand_ranks_played_this_round
    }

    /// The Eye's exact played-type set, when the client exposed one.
    pub fn eye_hands(&self) -> Option<&HashSet<HandRank>> {
        self.eye_hands.as_ref()
    }

    pub fn set_eye_hands(&mut self, hands: Option<HashSet<HandRank>>) {
        self.eye_hands = hands;
    }

    /// Money paid by Gold cards held at round end, including Mime and
    /// Blueprint/Brainstorm copies of held-retrigger effects.
    pub fn held_gold_money(&mut self, played: &[usize]) -> usize {
        let selected: HashSet<usize> = played.iter().copied().collect();
        let held: Vec<Card> = self
            .available
            .cards()
            .into_iter()
            .filter(|card| {
                !selected.contains(&card.id)
                    && card.enhancement == Some(Enhancement::Gold)
                    && !self.is_card_debuffed(card)
            })
            .collect();

        held.into_iter()
            .map(|card| 3 * self.trigger_count_held(&card))
            .sum()
    }

    /// Joker instance ids explicitly disabled by the client. A disabled Joker
    /// still occupies its slot and keeps its sell value.
    pub fn debuffed_joker_ids(&self) -> &HashSet<usize> {
        &self.debuffed_jokers
    }

    /// Card ids explicitly debuffed by the client (The Pillar's previously
    /// played cards, modded bosses, etc.).
    pub fn debuffed_card_ids(&self) -> &HashSet<usize> {
        &self.debuffed_cards
    }

    /// Card ids played during the current ante (Small/Big/Boss).
    pub fn played_this_ante(&self) -> &HashSet<usize> {
        &self.played_this_ante
    }

    /// Whether Luchador was sold, disabling the current Boss Blind.
    pub fn boss_disabled_by_luchador(&self) -> bool {
        self.boss_disabled_by_luchador
    }

    /// Whether a sale disabled the current Boss Blind (Verdant Leaf, etc.).
    pub fn boss_disabled_by_sale(&self) -> bool {
        self.boss_disabled_by_sale
    }

    /// Whether the Boss Blind's ability triggered this hand.
    pub fn boss_triggered_this_hand(&self) -> bool {
        self.boss_triggered_this_hand
    }

    /// Whether a joker's ability is disabled. Crimson Heart's choice only
    /// applies while that boss is active; Luchador/Chicot disabling the boss
    /// also stops the debuff.
    pub fn is_joker_debuffed(&self, instance_id: usize) -> bool {
        self.active_boss() == Some(BossBlind::CrimsonHeart)
            && self.debuffed_jokers.contains(&instance_id)
    }

    pub fn is_card_debuffed(&self, card: &Card) -> bool {
        if self.debuffed_cards.contains(&card.id) {
            return true;
        }
        match self.active_boss() {
            Some(BossBlind::Club) => self.matches_suit(card, Suit::Club),
            Some(BossBlind::Goad) => self.matches_suit(card, Suit::Spade),
            Some(BossBlind::Head) => self.matches_suit(card, Suit::Heart),
            Some(BossBlind::Window) => self.matches_suit(card, Suit::Diamond),
            Some(BossBlind::Plant) => self.is_face_card(card),
            Some(BossBlind::Pillar) => self.played_this_ante.contains(&card.id),
            // Every non-Joker card is debuffed while Verdant Leaf is active.
            // This helper only ever sees playing cards, so no area check.
            Some(BossBlind::VerdantLeaf) => true,
            _ => false,
        }
    }

    /// Active hand-classification rules from owned jokers.
    pub fn hand_rules(&self) -> HandRules {
        let flags = &self.effect_registry.rule_flags;
        HandRules {
            four_fingers: flags.contains(&RuleFlag::FourFingers),
            shortcut: flags.contains(&RuleFlag::Shortcut),
            smeared: flags.contains(&RuleFlag::Smeared),
        }
    }

    pub fn has_splash(&self) -> bool {
        self.effect_registry.rule_flags.contains(&RuleFlag::Splash)
    }

    /// Suit matching including Smeared Joker. Wild matches every suit; Stone
    /// matches none.
    pub fn matches_suit(&self, card: &Card, suit: Suit) -> bool {
        if card.enhancement == Some(Enhancement::Stone) {
            return false;
        }
        if card.matches_suit(suit) {
            return true;
        }
        if self.hand_rules().smeared {
            let red = |suit: Suit| matches!(suit, Suit::Heart | Suit::Diamond);
            red(card.suit) == red(suit)
        } else {
            false
        }
    }

    // Filters debuffed cards out of a collection
    pub(crate) fn non_debuffed<'a>(&self, cards: impl IntoIterator<Item = &'a Card>) -> Vec<Card> {
        cards
            .into_iter()
            .filter(|c| !self.is_card_debuffed(c))
            .copied()
            .collect()
    }

    /// The most frequently played hand this run (Royal Flush counts as
    /// Straight Flush).
    pub fn most_played_hand_rank(&self) -> HandRank {
        HandRank::iter()
            // royal flush has no storage slot of its own, its counted as straight flush
            .filter(|r| *r != HandRank::RoyalFlush)
            .max_by_key(|r| self.planetarium.level(*r).plays)
            .unwrap_or(HandRank::HighCard)
    }

    // Every card the player owns this run, regardless of whether it's
    // currently undrawn, in hand, or already discarded this round.
    // `self.deck` alone is only the undrawn remainder mid-round.
    pub(crate) fn full_deck(&self) -> Vec<Card> {
        let mut all = self.deck.cards();
        all.extend(self.available.cards());
        all.extend(self.discarded.clone());
        all
    }

    /// Current mult, including its fractional part.
    #[inline]
    pub fn mult_value(&self) -> f64 {
        self.mult
    }

    /// Set the full mult value. Negative and NaN inputs are clamped to zero
    /// so a malformed effect can never poison a whole scoring pass.
    #[inline]
    pub fn set_mult_value(&mut self, value: f64) {
        self.mult = sanitize_non_negative(value);
    }

    /// Multiply mult by `factor` while preserving fractions. Infinity is
    /// allowed to propagate (it represents an unbounded score), NaN is not.
    #[inline]
    pub fn multiply_mult(&mut self, factor: f64) {
        self.set_mult_value(self.mult * factor);
    }

    /// Add to mult while preserving fractions.
    #[inline]
    pub fn add_mult(&mut self, add: f64) {
        self.set_mult_value(self.mult + add);
    }

    /// Legacy alias for [`Game::add_mult`] kept for callers written against
    /// the old integer-plus-fraction representation.
    #[inline]
    pub fn add_mult_frac(&mut self, add: f64) {
        self.add_mult(add);
    }

    fn normalized_probability(&self, numerator: u32, denominator: u32) -> (u32, u32, f64) {
        let numerator = if self
            .effect_registry
            .rule_flags
            .contains(&RuleFlag::DoubleProb)
        {
            numerator.saturating_mul(2)
        } else {
            numerator
        };
        let numerator = numerator.saturating_mul(self.prob_mult);
        let probability = numerator.min(denominator) as f64 / denominator.max(1) as f64;
        (numerator, denominator, probability)
    }

    fn prob_expected_value(&mut self, numerator: u32, denominator: u32) -> f64 {
        let (numerator, denominator, probability) =
            self.normalized_probability(numerator, denominator);
        self.prob_trace.push((numerator, denominator));
        probability
    }

    /// Add `amount` Mult with probability `numerator / denominator`. In
    /// `Expected` mode this adds the expected fraction and returns false.
    pub(crate) fn prob_add_mult_frac(
        &mut self,
        amount: f64,
        numerator: u32,
        denominator: u32,
    ) -> bool {
        match self.prob_mode {
            ProbMode::Expected => {
                let probability = self.prob_expected_value(numerator, denominator);
                self.add_mult_frac(amount * probability);
                false
            }
            ProbMode::Count => {
                self.prob_expected_value(numerator, denominator);
                false
            }
            _ => {
                if self.prob_roll(numerator, denominator) {
                    self.add_mult_frac(amount);
                    true
                } else {
                    false
                }
            }
        }
    }

    /// Add money with probability `numerator / denominator`.
    pub(crate) fn prob_add_money(
        &mut self,
        amount: usize,
        numerator: u32,
        denominator: u32,
    ) -> bool {
        match self.prob_mode {
            ProbMode::Expected => {
                let probability = self.prob_expected_value(numerator, denominator);
                self.expected_money += amount as f64 * probability;
                false
            }
            ProbMode::Count => {
                self.prob_expected_value(numerator, denominator);
                false
            }
            _ => {
                if self.prob_roll(numerator, denominator) {
                    self.money += amount;
                    true
                } else {
                    false
                }
            }
        }
    }

    /// Multiply Mult by `factor` with probability `numerator / denominator`.
    pub(crate) fn prob_multiply(&mut self, factor: f64, numerator: u32, denominator: u32) -> bool {
        match self.prob_mode {
            ProbMode::Expected => {
                let probability = self.prob_expected_value(numerator, denominator);
                self.multiply_mult(1.0 + (factor - 1.0) * probability);
                false
            }
            ProbMode::Count => {
                self.prob_expected_value(numerator, denominator);
                false
            }
            _ => {
                if self.prob_roll(numerator, denominator) {
                    self.multiply_mult(factor);
                    true
                } else {
                    false
                }
            }
        }
    }

    /// Add a uniform range value to Mult. `Expected` uses the midpoint.
    pub(crate) fn prob_add_range(&mut self, min: f64, max: f64) {
        match self.prob_mode {
            ProbMode::Expected => {
                self.range_trace.push((min, max));
                self.add_mult_frac((min + max) / 2.0);
            }
            ProbMode::Count => self.range_trace.push((min, max)),
            _ => {
                let value = self.random_range(min, max);
                self.add_mult_frac(value);
            }
        }
    }

    /// Roll a probability whose outcome does not affect score (e.g. a tarot
    /// generator). `Expected` records the call site and returns false.
    pub(crate) fn prob_note(&mut self, numerator: u32, denominator: u32) -> bool {
        if self.prob_mode == ProbMode::Expected {
            self.prob_expected_value(numerator, denominator);
            false
        } else {
            self.prob_roll(numerator, denominator)
        }
    }

    pub fn prob_roll(&mut self, numerator: u32, denominator: u32) -> bool {
        let (numerator, denominator, _) = self.normalized_probability(numerator, denominator);
        match self.prob_mode {
            ProbMode::Sampled => self.backend.prob_roll(numerator, denominator),
            ProbMode::Count => {
                self.prob_trace.push((numerator, denominator));
                false
            }
            ProbMode::Scripted => {
                let outcome = self
                    .prob_script
                    .get(self.prob_script_pos)
                    .copied()
                    .unwrap_or(false);
                self.prob_script_pos += 1;
                outcome
            }
            ProbMode::Expected => {
                // An unmigrated probabilistic call site cannot be handled
                // analytically. The caller discards this pass and reruns the
                // exact branch enumeration.
                self.expected_unsupported = true;
                false
            }
        }
    }

    /// Cash minus debt. Negative only while Credit Card is held.
    pub fn available_money(&self) -> i64 {
        self.money as i64 - self.debt as i64
    }

    pub fn credit_limit(&self) -> i64 {
        let limit = self
            .jokers
            .iter()
            .filter(|j| matches!(j, Jokers::CreditCard(_)))
            .count() as i64
            * 20;
        limit
    }

    fn ensure_affordable(&self, cost: usize) -> Result<(), GameError> {
        if cost <= self.money {
            return Ok(());
        }
        let shortfall = (cost - self.money) as i64;
        if (self.debt as i64 + shortfall) > self.credit_limit() {
            return Err(GameError::InvalidBalance);
        }
        Ok(())
    }

    /// Spend cash, dipping into debt only up to the Credit Card limit.
    pub(crate) fn spend(&mut self, cost: usize) -> Result<(), GameError> {
        if cost <= self.money {
            self.money -= cost;
            return Ok(());
        }
        let shortfall = (cost - self.money) as i64;
        if (self.debt as i64 + shortfall) > self.credit_limit() {
            return Err(GameError::InvalidBalance);
        }
        self.debt += shortfall as usize;
        self.money = 0;
        Ok(())
    }

    fn has_showman(&self) -> bool {
        self.jokers
            .iter()
            .any(|j| matches!(j, Jokers::Showman(_)) && !self.is_joker_debuffed(j.instance_id()))
    }

    fn has_astronomer(&self) -> bool {
        self.jokers
            .iter()
            .any(|j| matches!(j, Jokers::Astronomer(_)) && !self.is_joker_debuffed(j.instance_id()))
    }

    /// Uniform random value in `[min, max]`. `Count` records the range,
    /// `Sampled` draws, and `Scripted` consumes a forced value.
    pub fn random_range(&mut self, min: f64, max: f64) -> f64 {
        match self.prob_mode {
            ProbMode::Sampled => {
                let lo = min.floor() as i64;
                let hi = max.ceil() as i64;
                self.backend.roll_int(lo.max(0) as u32, hi.max(0) as u32) as f64
            }
            ProbMode::Count => {
                self.range_trace.push((min, max));
                min
            }
            ProbMode::Scripted => {
                let value = self
                    .range_script
                    .get(self.range_script_pos)
                    .copied()
                    .unwrap_or(min);
                self.range_script_pos += 1;
                value
            }
            ProbMode::Expected => {
                self.expected_unsupported = true;
                min
            }
        }
    }

    /// Replace the RNG backend with a deterministic fast RNG. Used by the
    /// simulator so each Monte Carlo world can vary probabilistic effects
    /// while keeping the draw-pile order fixed.
    pub fn reseed(&mut self, seed: u64) {
        self.backend = Backend::Fast(FastBackend::new(ChaCha8Rng::seed_from_u64(seed)));
        self.seed = seed;
    }

    /// Evaluate a hypothetical play without mutating `self`.
    ///
    /// The played cards must be cards currently in `available`; the remaining
    /// hand is treated as held. Probabilistic scoring effects are resolved
    /// exactly by enumerating their outcomes (up to a cap) and returned as an
    /// expected score/money, so the search never has to sample to rank plays.
    ///
    /// Returns `None` if the selection is not a legal play (empty or more than
    /// five cards).
    pub fn calc_score_pure(&self, played: &[Card]) -> Option<ScoreEvaluation> {
        let made = SelectHand::new(played.to_vec())
            .best_hand_with_rules(self.hand_rules())
            .ok()?;
        self.calc_score_pure_made(played, made)
    }

    /// Same as [`calc_score_pure`], with a made hand already computed by the
    /// caller. `made` must describe the same selected cards; this avoids
    /// recomputing hand classification for every subset in the planner.
    pub fn calc_score_pure_made(&self, played: &[Card], made: MadeHand) -> Option<ScoreEvaluation> {
        self.calc_score_pure_inner(played, made, true)
    }

    /// Score/money/min/max without cloning `jokers_after`. Hot search paths
    /// rank plays but never consume the post-play joker state.
    pub fn calc_score_pure_summary(&self, played: &[Card]) -> Option<ScoreEvaluation> {
        let made = SelectHand::new(played.to_vec())
            .best_hand_with_rules(self.hand_rules())
            .ok()?;
        self.calc_score_pure_inner(played, made, false)
    }

    /// [`calc_score_pure_summary`] with a precomputed made hand.
    pub fn calc_score_pure_made_summary(
        &self,
        played: &[Card],
        made: MadeHand,
    ) -> Option<ScoreEvaluation> {
        self.calc_score_pure_inner(played, made, false)
    }

    fn calc_score_pure_inner(
        &self,
        played: &[Card],
        made: MadeHand,
        collect_jokers: bool,
    ) -> Option<ScoreEvaluation> {
        // The analytic path is a search-ranking approximation because the
        // client floors the final score; keep the public/full evaluation
        // (`collect_jokers`) on the bit-exact branch enumeration.
        if self.fast_prob_scoring && !collect_jokers {
            if let Some(evaluation) = self.calc_score_pure_expected(played, &made, false) {
                return Some(evaluation);
            }
        }
        self.calc_score_pure_exact(played, made, collect_jokers)
    }

    /// Analytic expected score for independent scoring probabilities. Returns
    /// `None` when a correlated effect (Lucky Cat, Space Joker), money-scaling
    /// joker, or unmigrated probabilistic call site requires the exact branch
    /// enumeration.
    fn calc_score_pure_expected(
        &self,
        played: &[Card],
        made: &MadeHand,
        collect_jokers: bool,
    ) -> Option<ScoreEvaluation> {
        if self.jokers.iter().any(|joker| {
            matches!(joker, Jokers::LuckyCat(_) | Jokers::SpaceJoker(_))
                && !self.is_joker_debuffed(joker.instance_id())
        }) {
            return None;
        }

        let hand_cards = self.available.cards();
        let selected: HashSet<usize> = played.iter().map(|card| card.id).collect();
        let available = Available::from_cards(
            hand_cards
                .iter()
                .map(|card| (*card, selected.contains(&card.id)))
                .collect(),
        );

        let mut game = self.clone();
        game.available = available.clone();
        game.plays = self.plays.saturating_sub(1);
        game.prob_mode = ProbMode::Expected;
        game.expected_money = 0.0;
        game.expected_unsupported = false;
        game.prob_trace.clear();
        game.range_trace.clear();
        let score = game.calc_score(made.clone());

        if game.expected_unsupported {
            return None;
        }
        // Probabilistic money changes Bull/Bootstraps if they are present.
        // Their integer floor makes the analytic expected score inexact.
        if game.expected_money > 0.0
            && self.jokers.iter().any(|joker| {
                matches!(joker, Jokers::Bull(_) | Jokers::Bootstraps(_))
                    && !self.is_joker_debuffed(joker.instance_id())
            })
        {
            return None;
        }

        let triggers = game.prob_trace.clone();
        let ranges = game.range_trace.clone();
        let money_delta =
            (game.available_money() - self.available_money()) as f64 + game.expected_money;

        if triggers.is_empty() && ranges.is_empty() {
            return Some(ScoreEvaluation {
                score: score,
                money_delta,
                min_score: score,
                max_score: score,
                triggers: 0,
                exact: true,
                jokers_after: if collect_jokers {
                    game.jokers.clone()
                } else {
                    Vec::new()
                },
            });
        }

        // Every scoring proc is monotone: all-fail is the minimum and
        // all-succeed is the maximum. Range effects use their endpoint.
        let low = self.calc_score_scripted(made, &available, &triggers, &ranges, false, false)?;
        let high = self.calc_score_scripted(made, &available, &triggers, &ranges, true, true)?;

        Some(ScoreEvaluation {
            score: score,
            money_delta,
            min_score: low.min(high),
            max_score: low.max(high),
            triggers: triggers.len() + ranges.len(),
            exact: true,
            jokers_after: if collect_jokers {
                game.jokers.clone()
            } else {
                Vec::new()
            },
        })
    }

    fn calc_score_scripted(
        &self,
        made: &MadeHand,
        available: &Available,
        triggers: &[(u32, u32)],
        ranges: &[(f64, f64)],
        success: bool,
        range_max: bool,
    ) -> Option<f64> {
        let mut game = self.clone();
        game.available = available.clone();
        game.plays = self.plays.saturating_sub(1);
        game.prob_mode = ProbMode::Scripted;
        game.prob_script = vec![success; triggers.len()];
        game.prob_script_pos = 0;
        game.range_script = ranges
            .iter()
            .map(|(min, max)| if range_max { *max } else { *min })
            .collect();
        game.range_script_pos = 0;
        let score = game.calc_score(made.clone());
        // If outcomes changed the set of call sites the traces no longer
        // align; fall back to exact enumeration.
        if game.prob_script_pos != triggers.len() || game.range_script_pos != ranges.len() {
            return None;
        }
        Some(score)
    }

    fn calc_score_pure_exact(
        &self,
        played: &[Card],
        made: MadeHand,
        collect_jokers: bool,
    ) -> Option<ScoreEvaluation> {
        let hand_cards = self.available.cards();
        let selected: HashSet<usize> = played.iter().map(|card| card.id).collect();
        let available = Available::from_cards(
            hand_cards
                .iter()
                .map(|card| (*card, selected.contains(&card.id)))
                .collect(),
        );

        // Pass 1: find every probabilistic scoring call site. Outcomes do not
        // influence how many call sites are reached.
        let mut counter = self.clone();
        counter.available = available.clone();
        counter.plays = self.plays.saturating_sub(1);
        counter.prob_mode = ProbMode::Count;
        counter.prob_trace.clear();
        counter.range_trace.clear();
        let _ = counter.calc_score(made.clone());
        let triggers = counter.prob_trace.clone();
        let ranges = counter.range_trace.clone();

        if triggers.is_empty() && ranges.is_empty() {
            let mut game = self.clone();
            game.available = available;
            game.plays = self.plays.saturating_sub(1);
            game.prob_mode = ProbMode::Sampled;
            let score = game.calc_score(made);
            let money_delta = game.available_money() - self.available_money();
            return Some(ScoreEvaluation {
                score: score,
                money_delta: money_delta as f64,
                min_score: score,
                max_score: score,
                triggers: 0,
                exact: true,
                jokers_after: if collect_jokers {
                    game.jokers.clone()
                } else {
                    Vec::new()
                },
            });
        }

        // Uniform ranges (Misprint) are linear in Mult, so min/EV/max are
        // exact with three scripted passes.
        if triggers.is_empty() && !ranges.is_empty() {
            let run = |values: Vec<f64>, collect: bool| {
                let mut game = self.clone();
                game.available = available.clone();
                game.plays = self.plays.saturating_sub(1);
                game.prob_mode = ProbMode::Scripted;
                game.prob_script.clear();
                game.prob_script_pos = 0;
                game.range_script = values;
                game.range_script_pos = 0;
                let score = game.calc_score(made.clone());
                let money = game.available_money() - self.available_money();
                let jokers = if collect {
                    game.jokers.clone()
                } else {
                    Vec::new()
                };
                (score, money, jokers)
            };
            let min = run(ranges.iter().map(|(min, _)| *min).collect(), false);
            let max = run(ranges.iter().map(|(_, max)| *max).collect(), false);
            let mid = run(
                ranges.iter().map(|(min, max)| (min + max) / 2.0).collect(),
                collect_jokers,
            );
            return Some(ScoreEvaluation {
                score: mid.0,
                money_delta: mid.1 as f64,
                min_score: min.0,
                max_score: max.0,
                triggers: ranges.len(),
                exact: true,
                jokers_after: mid.2,
            });
        }

        // Enumerating 2^n outcomes is exact and cheap for realistic trigger
        // counts. Fall back to Monte Carlo only for pathological states.
        const MAX_EXACT_TRIGGERS: usize = 12;
        if triggers.len() <= MAX_EXACT_TRIGGERS {
            let mut expected_score = 0.0;
            let mut expected_money = 0.0;
            let mut min_score: f64 = f64::INFINITY;
            let mut max_score: f64 = 0.0;
            let mut jokers_after = if collect_jokers {
                self.jokers.clone()
            } else {
                Vec::new()
            };

            for mask in 0..(1u64 << triggers.len()) {
                let prob_script: Vec<bool> = (0..triggers.len())
                    .map(|index| (mask >> index) & 1 == 1)
                    .collect();
                let mut game = self.clone();
                game.available = available.clone();
                game.plays = self.plays.saturating_sub(1);
                game.prob_mode = ProbMode::Scripted;
                game.prob_script = prob_script.clone();
                game.prob_script_pos = 0;
                game.range_script = ranges.iter().map(|(min, max)| (min + max) / 2.0).collect();
                game.range_script_pos = 0;

                let score = game.calc_score(made.clone());
                let money_delta = game.available_money() - self.available_money();

                let mut weight = 1.0;
                for (index, (numerator, denominator)) in triggers.iter().enumerate() {
                    let probability =
                        (*numerator).min(*denominator) as f64 / (*denominator).max(1) as f64;
                    weight *= if (mask >> index) & 1 == 1 {
                        probability
                    } else {
                        1.0 - probability
                    };
                }

                expected_score += score * weight;
                expected_money += money_delta as f64 * weight;
                min_score = min_score.min(score);
                max_score = max_score.max(score);
                // The midpoint pass is right for the EV when uniform ranges
                // are linear in Mult, but it must not collapse the min/max.
                // Score the range endpoints with the same probabilistic
                // branch so a high Misprint/Bloodstone roll is inside the
                // reported bounds.
                if !ranges.is_empty() {
                    let run_range = |values: Vec<f64>| {
                        let mut game = self.clone();
                        game.available = available.clone();
                        game.plays = self.plays.saturating_sub(1);
                        game.prob_mode = ProbMode::Scripted;
                        game.prob_script = prob_script.clone();
                        game.prob_script_pos = 0;
                        game.range_script = values;
                        game.range_script_pos = 0;
                        game.calc_score(made.clone())
                    };
                    let low = run_range(ranges.iter().map(|(min, _)| *min).collect());
                    let high = run_range(ranges.iter().map(|(_, max)| *max).collect());
                    min_score = min_score.min(low).min(high);
                    max_score = max_score.max(low).max(high);
                }
                if mask == 0 && collect_jokers {
                    jokers_after = game.jokers.clone();
                }
            }

            return Some(ScoreEvaluation {
                score: expected_score,
                money_delta: expected_money,
                min_score,
                max_score,
                triggers: triggers.len() + ranges.len(),
                exact: true,
                jokers_after,
            });
        }

        const SAMPLES: usize = 256;
        let mut rng = rand::thread_rng();
        let mut total_score = 0.0;
        let mut total_money = 0.0;
        let mut min_score: f64 = f64::INFINITY;
        let mut max_score: f64 = 0.0;
        let mut jokers_after = if collect_jokers {
            self.jokers.clone()
        } else {
            Vec::new()
        };

        for sample in 0..SAMPLES {
            let mut game = self.clone();
            game.available = available.clone();
            game.plays = self.plays.saturating_sub(1);
            game.prob_mode = ProbMode::Scripted;
            game.prob_script = triggers
                .iter()
                .map(|(numerator, denominator)| {
                    let probability =
                        (*numerator).min(*denominator) as f64 / (*denominator).max(1) as f64;
                    rng.gen_bool(probability)
                })
                .collect();
            game.prob_script_pos = 0;

            let score = game.calc_score(made.clone());
            let money_delta = game.available_money() - self.available_money();
            total_score += score;
            total_money += money_delta as f64;
            min_score = min_score.min(score);
            max_score = max_score.max(score);
            if sample == 0 && collect_jokers {
                jokers_after = game.jokers.clone();
            }
        }

        Some(ScoreEvaluation {
            score: total_score / SAMPLES as f64,
            money_delta: total_money / SAMPLES as f64,
            min_score,
            max_score,
            triggers: triggers.len(),
            exact: false,
            jokers_after,
        })
    }

    pub fn calc_score(&mut self, hand: MadeHand) -> f64 {
        self.calc_score_inner(hand, None)
    }

    /// Same scoring pass as `calc_score`, plus an ordered `ScoreTrace` of
    /// every chips/mult contribution along the way.
    pub fn calc_score_traced(&mut self, hand: MadeHand) -> (f64, ScoreTrace) {
        let mut trace = ScoreTrace::default();
        let score = self.calc_score_inner(hand, Some(&mut trace));
        (score, trace)
    }

    fn record_step(
        &self,
        trace: &mut Option<&mut ScoreTrace>,
        source: ScoreSource,
        chips_before: f64,
        mult_before: f64,
        retrigger: bool,
    ) {
        let Some(t) = trace else {
            return;
        };
        // skip no-op checks (e.g. a Base-edition joker, a conditional
        // effect that didn't fire)
        if chips_before == self.chips && mult_before == self.mult {
            return;
        }
        t.0.push(ScoreStep {
            source,
            chips_before,
            chips_after: self.chips,
            mult_before,
            mult_after: self.mult,
            retrigger,
        });
    }

    // Extension point for retrigger (jokers + red seal)
    fn trigger_count_played(&mut self, card: &Card, is_first: bool) -> usize {
        let mut n = if card.seal == Some(Seal::Red) { 2 } else { 1 };
        for e in self.effect_registry.trigger_count_played.clone() {
            if let Effects::TriggerCountPlayed(f) = e {
                n += f.lock().unwrap()(self, *card, is_first);
            }
        }
        n
    }

    // Extension point for retrigger (jokers + red seal)
    pub(crate) fn trigger_count_held(&mut self, card: &Card) -> usize {
        let mut n = if card.seal == Some(Seal::Red) { 2 } else { 1 };
        for e in self.effect_registry.trigger_count_held.clone() {
            if let Effects::TriggerCountHeld(f) = e {
                n += f.lock().unwrap()(self, *card, false);
            }
        }
        n
    }

    fn calc_score_inner(&mut self, mut hand: MadeHand, mut trace: Option<&mut ScoreTrace>) -> f64 {
        self.boss_triggered_this_hand = false;
        self.first_face_id = None;

        // The Hook discards before any scoring or other boss effect. It runs
        // here (not in `play_selected`) so pure-score clones exercise it too.
        self.apply_hook_discard();

        // The Tooth charges $1 per played card before scoring; like the
        // client this may go into debt (Credit Card is not involved).
        if self.active_boss() == Some(BossBlind::Tooth) {
            let total = self.available_money() - hand.all.len() as i64;
            if total >= 0 {
                self.money = total as usize;
                self.debt = 0;
            } else {
                self.money = 0;
                self.debt = (-total) as usize;
            }
            self.boss_triggered_this_hand = true;
        }
        // The Ox zeroes dollars before scoring when the most-played hand
        // type (snapshotted at boss start) is played, so Bull/Bootstraps
        // already see zero.
        if self.active_boss() == Some(BossBlind::Ox)
            && self.boss_start_most_played_hand == Some(hand.rank.scoring_rank())
        {
            self.money = 0;
            self.debt = 0;
            self.boss_triggered_this_hand = true;
        }

        // The Mouth and The Eye debuff an entire hand: no hand level, cards,
        // jokers, or editions score. The Psychic debuffs the same way when
        // fewer than five cards are played. The play still counts as a played
        // hand and Matador still pays out.
        let full_hand_debuff = self.hand_debuffs(hand.rank)
            || (self.active_boss() == Some(BossBlind::Psychic) && hand.all.len() < 5);
        if full_hand_debuff {
            self.boss_triggered_this_hand = true;
            self.planetarium.play(hand.rank);
            self.hand_ranks_played_this_round
                .insert(hand.rank.scoring_rank());
            if let Some(eye) = &mut self.eye_hands {
                eye.insert(hand.rank.scoring_rank());
            }
            self.last_hand_rank = Some(hand.rank);
            let matadors = self
                .jokers
                .iter()
                .filter(|joker| matches!(joker, Jokers::Matador(_)))
                .count();
            self.money += 8 * matadors;
            return 0.0;
        }

        // Space Joker upgrades the hand before its base chips/mult are read.
        self.emit(GameEvent::BeforeScore(hand.rank));

        // compute chips and mult from hand level
        let chips_before = self.chips;
        let mult_before = self.mult;
        if self.active_boss() == Some(BossBlind::Arm) && self.planetarium.level(hand.rank).level > 1
        {
            self.planetarium.level_down(hand.rank);
            self.boss_triggered_this_hand = true;
        }
        let level = self.planetarium.play(hand.rank);
        let (level_chips, level_mult) = if self.active_boss() == Some(BossBlind::Flint) {
            // Client (blind.lua): max(floor(mult/2 + 0.5), 1) and
            // max(floor(chips/2 + 0.5), 0). Keep the floor explicit now
            // that level values are `f64`.
            self.boss_triggered_this_hand = true;
            (
                ((level.chips + 1.0) / 2.0).floor().max(0.0),
                ((level.mult + 1.0) / 2.0).floor().max(1.0),
            )
        } else {
            (level.chips, level.mult)
        };
        self.chips += level_chips;
        self.mult += level_mult;
        self.record_step(
            &mut trace,
            ScoreSource::HandLevel(hand.rank),
            chips_before,
            mult_before,
            false,
        );

        // Observatory: every held Planet card whose own hand is the one
        // being scored multiplies Mult by 1.5. Applied straight after the
        // hand level, before any card or joker contribution.
        if self.vouchers.observatory() {
            let matching = self
                .consumables
                .iter()
                .filter(|c| matches!(c, Consumable::Planet(p) if p.hand_rank() == hand.rank))
                .count();
            for _ in 0..matching {
                let chips_before = self.chips;
                let mult_before = self.mult;
                self.multiply_mult(1.5);
                self.record_step(
                    &mut trace,
                    ScoreSource::Voucher(Voucher::Observatory),
                    chips_before,
                    mult_before,
                    false,
                );
            }
        }

        // Hand modifiers (e.g. Midas Mask) must run before the scored cards so
        // an overwritten enhancement (Bonus -> Gold) is reflected in this hand.
        for e in self.effect_registry.on_modify_hand.clone() {
            if let Effects::OnModifyHand(f) = e {
                f.lock().unwrap()(self, &mut hand)
            }
        }

        // Cards that score in this pass. Splash makes every played card score;
        // Stone cards are excluded here and handled by the Stone kicker loop
        // below so their edition/seal is not applied twice.
        let scoring_cards: Vec<Card> = hand.scored_cards(self.has_splash());
        self.first_face_id = scoring_cards
            .iter()
            .find(|card| !self.is_card_debuffed(card) && self.is_face_card(card))
            .map(|card| card.id);

        // first card in original play order that's actually used in scoring:
        // either part of the made hand, or a stone kicker (which always scores).
        // ordinary kickers that never score don't count, even if played first.
        // Splash makes the first played card the first scoring card.
        let hand_ids: Vec<usize> = scoring_cards.iter().map(|c| c.id).collect();
        let first_played_id = if self.has_splash() {
            hand.all.first().map(|c| c.id)
        } else {
            hand.all
                .iter()
                .find(|c| hand_ids.contains(&c.id) || c.enhancement == Some(Enhancement::Stone))
                .map(|c| c.id)
        };

        // per-scored-card, rank chips, enhancements, editions
        for mut card in scoring_cards {
            if self.is_card_debuffed(&card) {
                self.boss_triggered_this_hand = true;
                continue;
            }
            let is_first = Some(card.id) == first_played_id;
            for trig in 0..self.trigger_count_played(&card, is_first) {
                let chips_before = self.chips;
                let mult_before = self.mult;

                // stone has no rank, skip normal chip value
                if card.enhancement != Some(Enhancement::Stone) {
                    self.chips += card.chips() as f64;
                }
                match card.enhancement {
                    Some(Enhancement::Bonus) => self.chips += 30.0,
                    Some(Enhancement::Mult) => self.mult += 4.0,
                    Some(Enhancement::Glass) => self.multiply_mult(self.glass_x_mult),
                    Some(Enhancement::Lucky) => {
                        let mut triggered = false;
                        triggered |= self.prob_add_mult_frac(20.0, 1, 5);
                        triggered |= self.prob_add_money(20, 1, 15);
                        if triggered {
                            self.emit(GameEvent::LuckyTriggered);
                        }
                    }
                    _ => {}
                }
                match card.edition {
                    Edition::Foil => self.chips += 50.0,
                    Edition::Holographic => self.mult += 10.0,
                    Edition::Polychrome => self.multiply_mult(1.5),
                    _ => {}
                }
                if card.seal == Some(Seal::Gold) {
                    self.money += 3;
                }

                // Per-card joker effects trigger in joker order for each
                // scoring event, after the card's own chips/enhancement.
                for e in self.effect_registry.on_card_scored.clone() {
                    if let Effects::OnCardScored(f) = e {
                        f.lock().unwrap()(self, card);
                    }
                    // Hiker mutates the stored card after this trigger.
                    // Retriggers use a local copy of the card, so refresh the
                    // permanent chips between triggers.
                    if let Some(updated) = self
                        .available
                        .cards()
                        .iter()
                        .find(|stored| stored.id == card.id)
                    {
                        card.bonus_chips = updated.bonus_chips;
                    }
                }

                self.record_step(
                    &mut trace,
                    ScoreSource::PlayedCard(card),
                    chips_before,
                    mult_before,
                    trig > 0,
                );
            }
        }

        // stone cards always score +50 chips, even as kickers outside the played
        // hand's own scoring subset.
        // still subject to the same retrigger rules as any other played card.
        for card in &hand.all {
            if card.enhancement == Some(Enhancement::Stone) {
                let mut card = *card;
                if self.is_card_debuffed(&card) {
                    self.boss_triggered_this_hand = true;
                    continue;
                }
                let is_first = Some(card.id) == first_played_id;
                for trig in 0..self.trigger_count_played(&card, is_first) {
                    let chips_before = self.chips;
                    let mult_before = self.mult;
                    self.chips += 50.0;
                    match card.edition {
                        Edition::Foil => self.chips += 50.0,
                        Edition::Holographic => self.mult += 10.0,
                        Edition::Polychrome => self.multiply_mult(1.5),
                        _ => {}
                    }
                    if card.seal == Some(Seal::Gold) {
                        self.money += 3;
                    }
                    for e in self.effect_registry.on_card_scored.clone() {
                        if let Effects::OnCardScored(f) = e {
                            f.lock().unwrap()(self, card);
                        }
                        if let Some(updated) = self
                            .available
                            .cards()
                            .iter()
                            .find(|stored| stored.id == card.id)
                        {
                            card.bonus_chips = updated.bonus_chips;
                        }
                    }
                    self.record_step(
                        &mut trace,
                        ScoreSource::StoneKicker(card),
                        chips_before,
                        mult_before,
                        trig > 0,
                    );
                }
            }
        }

        // held in hand effects (cards not played this hand)
        for card in self.available.not_selected() {
            if self.is_card_debuffed(&card) {
                // Held-card Matador trigger unconfirmed, real-game check needed.
                if matches!(
                    card.enhancement,
                    Some(Enhancement::Steel) | Some(Enhancement::Gold)
                ) {
                    self.boss_triggered_this_hand = true;
                }
                continue;
            }
            for trig in 0..self.trigger_count_held(&card) {
                let chips_before = self.chips;
                let mult_before = self.mult;
                match card.enhancement {
                    Some(Enhancement::Steel) => self.multiply_mult(1.5),
                    _ => {}
                }
                self.record_step(
                    &mut trace,
                    ScoreSource::HeldCard(card),
                    chips_before,
                    mult_before,
                    trig > 0,
                );
            }
        }

        // apply joker effects with per-joker edition ordering.
        // effects recomputed per joker, not read from EffectRegistry. Each joker's edition
        // bonus must sandwich its own OnScore closures in self.jokers order.
        for joker in self.jokers.clone() {
            if self.is_joker_debuffed(joker.instance_id()) {
                // Disabled Joker: no edition, no OnScore abilities. It still
                // holds its position for other Jokers that copy by position.
                continue;
            }
            let chips_before = self.chips;
            let mult_before = self.mult;
            match joker.edition() {
                Edition::Foil => self.chips += 50.0,
                Edition::Holographic => self.mult += 10.0,
                _ => {}
            }
            self.record_step(
                &mut trace,
                ScoreSource::Joker(joker.clone()),
                chips_before,
                mult_before,
                false,
            );

            for e in joker.effects(self) {
                if let Effects::OnScore(f) = e {
                    let chips_before = self.chips;
                    let mult_before = self.mult;
                    f.lock().unwrap()(self, hand.clone());
                    self.record_step(
                        &mut trace,
                        ScoreSource::Joker(joker.clone()),
                        chips_before,
                        mult_before,
                        false,
                    );
                }
            }

            if joker.edition() == Edition::Polychrome {
                let chips_before = self.chips;
                let mult_before = self.mult;
                self.multiply_mult(1.5);
                self.record_step(
                    &mut trace,
                    ScoreSource::Joker(joker.clone()),
                    chips_before,
                    mult_before,
                    false,
                );
            }

            // The client's Joker-on-Joker pass runs after this joker's main
            // effect: every Baseball Card multiplies Mult by 1.5 for each
            // Uncommon joker. Applying it here keeps the Baseball's own
            // edition (which resolves at the Baseball's position) after the
            // multipliers, matching the live order.
            let baseballs = self
                .jokers
                .iter()
                .filter(|other| {
                    matches!(other, Jokers::BaseballCard(_))
                        && !self.is_joker_debuffed(other.instance_id())
                })
                .count();
            if baseballs > 0 && joker.rarity() == Rarity::Uncommon {
                for _ in 0..baseballs {
                    let chips_before = self.chips;
                    let mult_before = self.mult;
                    self.multiply_mult(1.5);
                    self.record_step(
                        &mut trace,
                        ScoreSource::Joker(joker.clone()),
                        chips_before,
                        mult_before,
                        false,
                    );
                }
            }
        }

        // Seltzer's counter is per-hand and must decrement exactly once even
        // when Blueprint/Brainstorm copy its retrigger effect.
        let seltzers: Vec<usize> = self
            .jokers
            .iter()
            .filter(|joker| {
                matches!(joker, Jokers::Seltzer(_)) && !self.is_joker_debuffed(joker.instance_id())
            })
            .map(|joker| joker.instance_id())
            .collect();
        for id in seltzers {
            let Some(state) = self
                .jokers
                .iter()
                .find(|joker| joker.instance_id() == id)
                .map(|joker| joker.state())
            else {
                continue;
            };
            if state.counter - 1.0 <= 0.0 {
                if let Some(index) = self
                    .jokers
                    .iter()
                    .position(|joker| joker.instance_id() == id)
                {
                    self.destroy_joker_at(index);
                }
            } else if let Some(slot) = self.joker_state_mut(id) {
                slot.counter = state.counter - 1.0;
            }
        }

        // record after joker loop, not before (for CardSharp)
        self.hand_ranks_played_this_round
            .insert(hand.rank.scoring_rank());
        if let Some(eye) = &mut self.eye_hands {
            eye.insert(hand.rank.scoring_rank());
        }
        self.last_hand_rank = Some(hand.rank);

        // compute score
        let score = hand_score(self.chips, self.mult);

        // reset chips and mult
        self.mult = self.config.base_mult;
        self.chips = self.config.base_chips;

        score
    }

    /// Target score for the current blind.
    ///
    /// Every step stays in `f64`. `Ante::base` already returns infinity past
    /// ante 38, and infinity propagates through the 1.5x / boss multipliers
    /// instead of saturating to an integer.
    pub fn required_score(&self) -> f64 {
        if let Some(score) = self.required_score_override {
            return score;
        }
        let base = self.ante_current.base();
        match self.blind {
            None => base,
            Some(Blind::Small) => base,
            Some(Blind::Big) => base * 1.5,
            Some(Blind::Boss) => base * Self::boss_score_multiplier(self.active_boss()),
        }
    }

    /// The score the upcoming Boss Blind will require, based on
    /// `current_boss`, valid before boss blind is active.
    pub fn boss_required_score(&self) -> f64 {
        self.ante_current.base() * Self::boss_score_multiplier(self.current_boss)
    }

    /// --- Live-observation setters -------------------------------------
    //
    // These counters are normally derived from action history. When mirroring
    // a live game we only have the client's current values, so allow the
    // adapter to set them directly.

    pub fn set_hand_ranks_played_this_round(&mut self, ranks: HashSet<HandRank>) {
        self.hand_ranks_played_this_round = ranks;
    }

    /// Force `card_id` into the hand selection each hand (Cerulean Bell).
    /// Selects it immediately when it is already in the hand.
    pub fn set_forced_card_id(&mut self, card_id: usize) {
        self.forced_card_id = Some(card_id);
        if let Some(card) = self
            .available
            .cards()
            .into_iter()
            .find(|card| card.id == card_id)
        {
            let _ = self.available.select_card(card);
        }
    }

    /// Clear any forced card selection.
    pub fn clear_forced_card_id(&mut self) {
        self.forced_card_id = None;
    }

    /// Disable the active Boss Blind as a sale would (Verdant Leaf scaffolding).
    pub fn set_boss_disabled_by_sale(&mut self, disabled: bool) {
        self.boss_disabled_by_sale = disabled;
        if disabled {
            self.reveal_hidden_jokers();
        }
    }

    pub fn set_debuffed_cards(&mut self, ids: HashSet<usize>) {
        self.debuffed_cards = ids;
    }

    /// Whether the card's identity is hidden from the player.
    pub fn is_card_hidden(&self, id: usize) -> bool {
        self.hidden_cards.contains(&id)
    }

    /// Whether the Joker's identity is hidden from the player.
    pub fn is_joker_hidden(&self, instance_id: usize) -> bool {
        self.hidden_jokers.contains(&instance_id)
    }

    pub fn hidden_card_ids(&self) -> &HashSet<usize> {
        &self.hidden_cards
    }

    pub fn hidden_joker_ids(&self) -> &HashSet<usize> {
        &self.hidden_jokers
    }

    pub fn has_hidden_cards(&self) -> bool {
        !self.hidden_cards.is_empty()
    }

    pub fn has_hidden_jokers(&self) -> bool {
        !self.hidden_jokers.is_empty()
    }

    pub fn set_hidden_cards(&mut self, ids: HashSet<usize>) {
        self.hidden_cards = ids;
    }

    pub fn set_hidden_jokers(&mut self, ids: HashSet<usize>) {
        self.hidden_jokers = ids;
    }

    pub fn hide_card(&mut self, id: usize) {
        self.hidden_cards.insert(id);
    }

    pub fn hide_joker(&mut self, instance_id: usize) {
        self.hidden_jokers.insert(instance_id);
    }

    /// Reveal a card; returns whether it was hidden.
    pub fn reveal_card(&mut self, id: usize) -> bool {
        self.hidden_cards.remove(&id)
    }

    /// Reveal a Joker; returns whether it was hidden.
    pub fn reveal_joker(&mut self, instance_id: usize) -> bool {
        self.hidden_jokers.remove(&instance_id)
    }

    /// Reveal every face-down Joker. The client's `Blind:disable` flips Jokers
    /// face-up without restoring the pre-blind order, so the current lineup
    /// order is deliberately kept.
    pub fn reveal_hidden_jokers(&mut self) {
        self.hidden_jokers.clear();
    }

    /// Amber Acorn's blind-start effect. Every Joker is flipped face down and
    /// the lineup is shuffled.
    ///
    /// The client calls `G.jokers:shuffle('aajk')` three times when there is
    /// more than one Joker. A single uniform Fisher-Yates shuffle here is
    /// distributionally equivalent (both produce a uniform permutation) but
    /// not seed-identical, so same-seed live/sim Joker orders will differ.
    /// The original order is deliberately not recorded: the client never
    /// restores it.
    fn apply_amber_acorn(&mut self) {
        if self.jokers.is_empty() {
            return;
        }
        let ids: Vec<usize> = self
            .jokers
            .iter()
            .map(|joker| joker.instance_id())
            .collect();
        self.hidden_jokers.extend(ids);
        if self.jokers.len() > 1 {
            for index in (1..self.jokers.len()).rev() {
                let swap = self.backend.roll_int(0, index as u32) as usize;
                self.jokers.swap(index, swap);
            }
            // Blueprint/Brainstorm resolve their copied effect by position in
            // `self.jokers`, so the cached registry must be rebuilt.
            self.register_jokers();
        }
    }

    /// Clone for planner use with hidden hand identities replaced by a fixed
    /// unknown placeholder. Card ids and hidden flags are preserved so
    /// index-based plans still apply to the true game. Draw-pile composition
    /// and Joker identities stay visible: the player knows the deck's contents
    /// and the Joker set; only hidden hand values are secret.
    pub fn masked_for_planner(&self) -> Game {
        let mut masked = self.clone();
        for id in self.hidden_cards.iter().copied() {
            masked.available.mutate_card(id, |card| {
                // No "unknown" rank/suit exists in the model, so every masked
                // card becomes the same low-information placeholder.
                *card = Card {
                    value: Value::Two,
                    suit: Suit::Spade,
                    id: card.id,
                    edition: Edition::Base,
                    enhancement: None,
                    seal: None,
                    bonus_chips: 0,
                };
            });
        }
        masked
    }

    pub fn set_debuffed_jokers(&mut self, ids: HashSet<usize>) {
        self.debuffed_jokers = ids;
        // Keep the registry authoritative: callers should never need a
        // separate `register_jokers()` after changing the disabled set.
        self.register_jokers();
    }

    /// Pick the Joker disabled for the next hand. Crimson Heart re-rolls on
    /// every draw-to-hand, so simulated multi-hand lines must do the same.
    ///
    /// The client uses `pseudoseed('crimson_heart')`; this engine's Fast
    /// backend has no seed-backed stream for it, so this is a deterministic
    /// distributional stand-in rather than byte-identical RNG. The observable
    /// invariants match the client: exactly one disabled Joker while active,
    /// and the previous choice is excluded when another Joker is available.
    pub fn reroll_boss_hand_debuff(&mut self) {
        let previous: HashSet<usize> = std::mem::take(&mut self.debuffed_jokers);
        if self.active_boss() != Some(BossBlind::CrimsonHeart) || self.jokers.is_empty() {
            // Nothing to rebuild unless a stale disabled set was present.
            if !previous.is_empty() {
                self.register_jokers();
            }
            return;
        }
        let mut candidates: Vec<usize> = self
            .jokers
            .iter()
            .map(|joker| joker.instance_id())
            .filter(|id| !previous.contains(id))
            .collect();
        if candidates.is_empty() {
            // Single-Joker lineups (or every Joker already disabled) have no
            // alternative; the client also falls back to the whole lineup.
            candidates = self
                .jokers
                .iter()
                .map(|joker| joker.instance_id())
                .collect();
        }
        candidates.sort_unstable();
        let mix = |hash: u64, value: u64| (hash ^ value).wrapping_mul(0x0000_0100_0000_01b3);
        let mut hash = 0xcbf2_9ce4_8422_2325u64;
        hash = mix(hash, self.seed);
        hash = mix(hash, self.ante_current.value() as u64);
        hash = mix(hash, self.round as u64);
        hash = mix(hash, self.hands_played_this_round as u64);
        hash = mix(hash, self.discards_remaining as u64);
        hash = mix(hash, self.total_cards_discarded as u64);
        for id in &candidates {
            hash = mix(hash, *id as u64);
        }
        let index = (hash as usize) % candidates.len();
        self.debuffed_jokers.insert(candidates[index]);
        self.register_jokers();
    }

    /// Cerulean Bell keeps one random card selected each hand. Pick it when
    /// the hand is dealt, then preserve the choice across draw effects.
    fn ensure_forced_selection(&mut self) {
        if self.active_boss() != Some(BossBlind::CeruleanBell) {
            self.forced_card_id = None;
            return;
        }
        let cards = self.available.cards();
        if cards.is_empty() {
            self.forced_card_id = None;
            return;
        }
        if let Some(id) = self.forced_card_id {
            if let Some(card) = cards.iter().find(|card| card.id == id) {
                if !self.available.selected().iter().any(|card| card.id == id) {
                    let _ = self.available.select_card(*card);
                }
                return;
            }
        }
        let card = self.backend.pick_random_card(cards);
        self.forced_card_id = Some(card.id);
        let _ = self.available.select_card(card);
    }

    pub fn consecutive_hands_without_face_card(&self) -> usize {
        self.consecutive_hands_without_face_card
    }

    pub fn set_consecutive_hands_without_face_card(&mut self, count: usize) {
        self.consecutive_hands_without_face_card = count;
    }

    pub fn set_consecutive_hands_not_most_played_type(&mut self, count: usize) {
        self.consecutive_hands_not_most_played_type = count;
    }

    pub fn set_total_cards_discarded(&mut self, count: usize) {
        self.total_cards_discarded = count;
    }

    fn boss_score_multiplier(boss: Option<BossBlind>) -> f64 {
        match boss {
            Some(BossBlind::Wall) => 4.0,
            Some(BossBlind::VioletVessel) => 6.0,
            Some(BossBlind::Needle) => 1.0,
            _ => 2.0,
        }
    }

    /// Mr. Bones saves a losing final hand when at least 25% of the target
    /// was scored. The joker destroys itself.
    fn try_mr_bones(&mut self) -> bool {
        if self.score * 4.0 < self.required_score() {
            return false;
        }
        if let Some(idx) = self
            .jokers
            .iter()
            .position(|joker| matches!(joker, Jokers::MrBones(_)))
        {
            self.destroy_joker_at(idx);
            true
        } else {
            false
        }
    }

    fn calc_reward(&mut self, blind: Blind) -> Result<usize, GameError> {
        let mut interest =
            (self.available_money().max(0) as f32 * self.config.interest_rate).floor() as usize;
        let interest_max = self.interest_max();
        if interest > interest_max {
            interest = interest_max
        }
        let base = blind.reward();
        let hand_bonus = self.plays * self.config.money_per_hand;
        let reward = base + interest + hand_bonus;
        Ok(reward)
    }

    fn apply_tag(&mut self, instance: TagInstance) {
        match instance.tag {
            // Next-shop Joker rarity guarantees. Multiple tags are queued so
            // the 1.3b generator can honour every one.
            Tag::Uncommon => self.next_shop_forced_rarities.push(Rarity::Uncommon),
            Tag::Rare => self.next_shop_forced_rarities.push(Rarity::Rare),
            // Free, edition-bearing Joker. Keep the edition in the queue; the
            // shop generator decides which slot becomes that Joker.
            Tag::Negative => self.next_shop_free_joker_editions.push(Edition::Negative),
            Tag::Foil => self.next_shop_free_joker_editions.push(Edition::Foil),
            Tag::Holographic => self
                .next_shop_free_joker_editions
                .push(Edition::Holographic),
            Tag::Polychrome => self.next_shop_free_joker_editions.push(Edition::Polychrome),
            // Investment's client rule is a free initial shop after the Boss
            // Blind. `blind` still holds Small/Big at cash-out, but a cleared
            // Boss advances the ante and clears it to `None`. Requiring Boss
            // when a blind is present (and accepting `None` as "boss finished
            // or unknown") matches both cases. If the state cannot tell, the
            // flag is set and 1.3b consumes it.
            Tag::Investment => {
                if self.blind.is_none() || self.blind == Some(Blind::Boss) {
                    self.next_shop_free_initial = true;
                }
            }
            Tag::Voucher => self.next_shop_extra_vouchers += 1,
            // Reroll the upcoming Boss Blind, never to the one already set.
            Tag::Boss => {
                let ante = self.ante_current.as_i32();
                let current = self.current_boss;
                for _ in 0..64 {
                    let candidate = self.backend.draw_boss(ante);
                    if Some(candidate) != current {
                        self.current_boss = Some(candidate);
                        break;
                    }
                }
            }
            // Free pack vouchers. Standard/Charm/Meteor/Buffoon are Mega
            // packs; Ethereal is a normal Spectral pack. Sizes are fixed by
            // the tag itself and consumed by 1.3b.
            Tag::Standard => self.next_shop_free_packs.push(PackCategory::Standard),
            Tag::Charm => self.next_shop_free_packs.push(PackCategory::Arcana),
            Tag::Meteor => self.next_shop_free_packs.push(PackCategory::Celestial),
            Tag::Buffoon => self.next_shop_free_packs.push(PackCategory::Buffoon),
            Tag::Ethereal => self.next_shop_free_packs.push(PackCategory::Spectral),
            // Immediate money tags.
            Tag::Handy => self.money += self.total_hands_played,
            Tag::Garbage => self.money += self.unused_discards,
            Tag::Speed => self.money += 5 * self.skips,
            Tag::Economy => {
                let bonus = self.money.min(40);
                self.money += bonus;
            }
            // Double is a meta-tag: it duplicated the tag added after it and
            // is consumed by `add_tag`. Applying it does nothing by itself.
            Tag::Double => {}
            Tag::Juggle => self.next_round_hand_size_bonus += 3,
            Tag::D6 => self.next_shop_free_rerolls = true,
            Tag::TopUp => {
                let ante = self.ante_current.as_i32();
                let prob_mult = self.prob_mult;
                for _ in 0..2 {
                    if self.jokers.len() >= self.joker_slots() {
                        break;
                    }
                    let exclude = self.jokers.clone();
                    let mut joker =
                        self.backend
                            .gen_joker_of_rarity(ante, prob_mult, &exclude, Rarity::Common);
                    // Top-up Jokers never carry an edition or sticker.
                    joker.set_edition(Edition::Base);
                    joker.set_stickers(Stickers::default());
                    initialize_new_joker(&mut joker);
                    if !self.add_owned_joker(joker) {
                        break;
                    }
                }
            }
            Tag::Orbital => {
                let hand = instance
                    .orbital_hand
                    .unwrap_or_else(|| self.most_played_hand_rank());
                for _ in 0..3 {
                    self.planetarium.level_up(hand);
                }
            }
            // Coupon only covers the initial Joker/Consumable stock; it is
            // kept separate from Investment, which also covers packs.
            Tag::Coupon => self.next_shop_coupon = true,
        }
    }

    /// Bank a tag, resolving Double in the client's order: every Double
    /// already in the bank is consumed and the newly added tag is stored once
    /// per Double plus once for itself, orbital data included. Adding Double
    /// itself never duplicates.
    pub(crate) fn add_tag(&mut self, instance: TagInstance) {
        if instance.tag != Tag::Double {
            let doubles = self
                .tags
                .iter()
                .filter(|banked| banked.tag == Tag::Double)
                .count();
            if doubles > 0 {
                self.tags.retain(|banked| banked.tag != Tag::Double);
                for _ in 0..=doubles {
                    self.tags.push(instance);
                }
                return;
            }
        }
        self.tags.push(instance);
    }

    fn cashout(&mut self) -> Result<(), GameError> {
        for tag in std::mem::take(&mut self.tags) {
            self.apply_tag(tag);
        }
        let net = self.available_money() + self.reward as i64;
        if net >= 0 {
            self.money = net as usize;
            self.debt = 0;
        } else {
            self.money = 0;
            self.debt = (-net) as usize;
        }
        self.reward = 0;
        self.reroll_cost = self.base_reroll_cost();
        self.stage = Stage::Shop();
        self.free_rerolls = if self
            .jokers
            .iter()
            .any(|j| matches!(j, Jokers::ChaosTheClown(_)))
        {
            1
        } else {
            0
        };
        self.backend.set_showman(self.has_showman());
        self.refresh_voucher_offer();
        let planetarium = self.planetarium.clone();
        let held_consumables = self.consumables.clone();
        let held_jokers = self.jokers.clone();
        let vouchers = self.vouchers.clone();
        let ctx = self.shop_context(&planetarium, &held_consumables, &held_jokers, &vouchers);
        self.shop.refresh(&ctx, &mut self.backend);
        self.apply_pending_shop_tags();
        Ok(())
    }

    /// Consume the one-shot tag effects queued by `apply_tag` against the
    /// shop that `cashout` just generated.
    ///
    /// Only `cashout` calls this. Rerolls, card refreshes, and live imports
    /// never reach it, so a tag cannot be applied twice or modify a
    /// client-authoritative shop; every field is cleared after one use.
    ///
    /// The 1.3a queues are per-tag-category, so the original cross-category
    /// bank order is not recoverable. Within each queue order is preserved;
    /// across queues, edition tags see the generated stock first, then
    /// forced-rarity tags append Jokers, then the shop-wide free flags,
    /// vouchers, packs, and reroll price are applied.
    fn apply_pending_shop_tags(&mut self) {
        let has_pending = !self.next_shop_forced_rarities.is_empty()
            || !self.next_shop_free_joker_editions.is_empty()
            || self.next_shop_free_initial
            || self.next_shop_extra_vouchers > 0
            || !self.next_shop_free_packs.is_empty()
            || self.next_shop_free_rerolls
            || self.next_shop_coupon;
        if !has_pending {
            return;
        }

        let planetarium = self.planetarium.clone();
        let held_consumables = self.consumables.clone();
        let held_jokers = self.jokers.clone();
        let vouchers = self.vouchers.clone();
        let ctx = self.shop_context(&planetarium, &held_consumables, &held_jokers, &vouchers);

        // Edition tags target only the Jokers that shop generation actually
        // rolled. Record that boundary before forced-rarity tags append more.
        let initial_jokers = self.shop.jokers.len();
        for edition in std::mem::take(&mut self.next_shop_free_joker_editions) {
            let Some(offer) = self.shop.jokers[..initial_jokers]
                .iter_mut()
                .find(|offer| offer.item.edition() == Edition::Base)
            else {
                // The initial shop rolled no base-edition Joker. The client
                // has nothing to attach the edition to, so the tag is dropped
                // rather than inventing an extra Joker.
                continue;
            };
            offer.item.set_edition(edition);
            offer.free = true;
        }

        let mut exclude = held_jokers.clone();
        exclude.extend(self.shop.jokers.iter().map(|offer| offer.item.clone()));
        let prob_mult = self.prob_mult;
        for rarity in std::mem::take(&mut self.next_shop_forced_rarities) {
            let joker = self
                .backend
                .gen_joker_of_rarity(ctx.ante, prob_mult, &exclude, rarity);
            exclude.push(joker.clone());
            let mut offer = JokerOffer::new(joker);
            offer.free = true;
            self.shop.jokers.push(offer);
        }

        if self.next_shop_free_initial {
            for offer in &mut self.shop.jokers {
                offer.free = true;
            }
            for offer in &mut self.shop.consumables {
                offer.free = true;
            }
            for offer in &mut self.shop.packs {
                offer.free = true;
            }
        }
        // Coupon covers only Jokers and Consumables, never packs or vouchers.
        if self.next_shop_coupon {
            for offer in &mut self.shop.jokers {
                offer.free = true;
            }
            for offer in &mut self.shop.consumables {
                offer.free = true;
            }
        }

        for _ in 0..self.next_shop_extra_vouchers {
            let Some(voucher) = self.backend.gen_voucher(ctx.ante, &vouchers) else {
                break;
            };
            if self.shop.vouchers.iter().any(|offer| offer.item == voucher) {
                // The draw duplicated an offer already on the shelf. Fall
                // back to the first still-offerable voucher so the tag always
                // widens the shelf instead of silently doing nothing.
                let fallback = vouchers
                    .offerable()
                    .into_iter()
                    .find(|v| !self.shop.vouchers.iter().any(|o| o.item == *v));
                let Some(fallback) = fallback else {
                    break;
                };
                self.shop.vouchers.push(VoucherOffer::from(fallback));
            } else {
                self.shop.vouchers.push(VoucherOffer::from(voucher));
            }
        }

        for category in std::mem::take(&mut self.next_shop_free_packs) {
            // Standard/Charm/Meteor/Buffoon grant Mega packs; Ethereal grants
            // a Normal Spectral pack.
            let size = if category == PackCategory::Spectral {
                PackSize::Normal
            } else {
                PackSize::Mega
            };
            let mut pack = self.backend.gen_pack_of(&ctx, category, size);
            // Tag packs go through the same Telescope adjustment as the two
            // packs `Shop::refresh` stocks.
            apply_telescope(&mut pack, &ctx);
            let mut offer = PackOffer::new(pack);
            offer.free = true;
            self.shop.packs.push(offer);
        }

        if self.next_shop_free_rerolls {
            // D6: the next shop's reroll price starts at $0. `reroll` then
            // increments it after each paid reroll ($1, $2, ...); a free
            // reroll from Chaos the Clown is consumed first and leaves the
            // price at $0.
            self.reroll_cost = 0;
        }

        self.next_shop_forced_rarities.clear();
        self.next_shop_free_initial = false;
        self.next_shop_free_joker_editions.clear();
        self.next_shop_extra_vouchers = 0;
        self.next_shop_free_packs.clear();
        self.next_shop_free_rerolls = false;
        self.next_shop_coupon = false;
    }

    /// Draws this ante's voucher the first time its shop opens. Within an
    /// ante the offer is left alone: it survives rerolls, and once bought
    /// the slot stays empty until the next ante.
    fn refresh_voucher_offer(&mut self) {
        // Strictly forward: Hieroglyph/Petroglyph walk the ante backwards,
        // and an ante already drawn for must not offer a second voucher.
        if self.voucher_ante.is_some_and(|a| self.ante_current <= a) {
            return;
        }
        self.voucher_ante = Some(self.ante_current);
        let vouchers = self.vouchers.clone();
        self.shop.vouchers = self
            .backend
            .gen_voucher(self.ante_current.as_i32(), &vouchers)
            .map(VoucherOffer::from)
            .into_iter()
            .collect();
    }

    pub(crate) fn reroll(&mut self) -> Result<(), GameError> {
        if self.stage != Stage::Shop() {
            return Err(GameError::InvalidStage);
        }
        if self.free_rerolls > 0 {
            self.free_rerolls -= 1;
        } else {
            self.spend(self.reroll_cost)?;
            self.reroll_cost += 1;
        }
        self.rerolls_this_shop += 1;
        self.emit(GameEvent::Reroll);
        let planetarium = self.planetarium.clone();
        let mut held = self.consumables.clone();
        held.extend(self.shop.consumables.iter().map(|offer| offer.item.clone()));
        let mut held_jokers = self.jokers.clone();
        held_jokers.extend(self.shop.jokers.iter().map(|offer| offer.item.clone()));
        let vouchers = self.vouchers.clone();
        // Note: `refresh_cards`, not `refresh` — rerolls leave the packs
        // and the voucher offer untouched.
        let ctx = self.shop_context(&planetarium, &held, &held_jokers, &vouchers);
        self.shop.refresh_cards(&ctx, &mut self.backend);
        Ok(())
    }

    pub(crate) fn sell_joker(&mut self, idx: usize) -> Result<(), GameError> {
        if matches!(self.stage, Stage::End(_)) {
            return Err(GameError::InvalidStage);
        }
        if idx >= self.jokers.len() {
            return Err(GameError::InvalidAction);
        }
        let sold_debuffed = self.is_joker_debuffed(self.jokers[idx].instance_id());
        self.money += self.jokers[idx].sell_value();
        let sold = self.jokers.remove(idx);
        self.jokers_sold += 1;
        // A disabled Joker's OnSell ability is inert, but its slot and sell
        // value still behave normally.
        if !sold_debuffed {
            for e in sold.effects(self) {
                if let Effects::OnSell(f) = e {
                    f.lock().unwrap()(self);
                }
            }
        }
        self.debuffed_jokers.remove(&sold.instance_id());
        // Selling any Joker disables Verdant Leaf and clears its debuffs.
        if self.active_boss() == Some(BossBlind::VerdantLeaf) {
            self.boss_disabled_by_sale = true;
            self.debuffed_cards.clear();
        }
        if sold.edition() == Edition::Negative {
            self.config.joker_slots = self.config.joker_slots.saturating_sub(1);
        }
        // Only unlock if this was the last owned copy (Showman is the only
        // way to own more than one) — a discriminant compare, matching
        // shop.rs's own exclude-list comparisons, since Jokers' derived
        // Eq also compares edition/stickers, not just "which joker".
        let still_owned = self
            .jokers
            .iter()
            .any(|j| std::mem::discriminant(j) == std::mem::discriminant(&sold));
        if !still_owned {
            self.backend.on_joker_sold(&sold);
        }
        self.effect_registry
            .register_jokers(self.jokers.clone(), &self.clone());
        self.emit(GameEvent::JokerSold(sold));
        Ok(())
    }

    pub(crate) fn sell_consumable(&mut self, idx: usize) -> Result<(), GameError> {
        if matches!(self.stage, Stage::End(_)) {
            return Err(GameError::InvalidStage);
        }
        if idx >= self.consumables.len() {
            return Err(GameError::InvalidAction);
        }
        self.money += self.consumables[idx].sell_value() + self.consumable_sell_bonus;
        self.cards_sold += 1;
        self.consumables.remove(idx);
        Ok(())
    }

    pub(crate) fn buy_joker(&mut self, mut joker: Jokers) -> Result<(), GameError> {
        if self.stage != Stage::Shop() {
            return Err(GameError::InvalidStage);
        }
        if joker.edition() == Edition::Negative {
            self.config.joker_slots =
                (self.config.joker_slots + 1).min(self.config.joker_slots_max);
        }
        if self.jokers.len() >= self.joker_slots() {
            return Err(GameError::NoAvailableSlot);
        }
        let offer = self
            .shop
            .joker_offer(&joker)
            .cloned()
            .ok_or(GameError::NoJokerMatch)?;
        let cost = offer.effective_cost(self.vouchers.discount_pct());
        self.ensure_affordable(cost)?;
        self.shop.buy_joker(&joker)?;
        self.spend(cost)?;
        self.backend.on_joker_bought(&joker);
        initialize_new_joker(&mut joker);
        self.jokers.push(joker);
        self.effect_registry
            .register_jokers(self.jokers.clone(), &self.clone());
        Ok(())
    }

    pub(crate) fn buy_consumable(&mut self, consumable: Consumable) -> Result<(), GameError> {
        if self.stage != Stage::Shop() {
            return Err(GameError::InvalidStage);
        }
        if self.consumables.len() >= self.consumable_slots() {
            return Err(GameError::NoAvailableSlot);
        }
        let offer = self
            .shop
            .consumable_offer(&consumable)
            .cloned()
            .ok_or(GameError::NoConsumableMatch)?;
        let cost = if self.has_astronomer() && matches!(consumable, Consumable::Planet(_)) {
            0
        } else {
            offer.effective_cost(self.vouchers.discount_pct())
        };
        self.ensure_affordable(cost)?;
        self.shop.buy_consumable(&consumable)?;
        self.spend(cost)?;
        self.consumables.push(consumable);
        Ok(())
    }

    /// Redeems the shop's voucher offer. Permanent for the run — there is
    /// no sell action, and the slot stays empty until the next ante.
    pub(crate) fn buy_voucher(&mut self, voucher: Voucher) -> Result<(), GameError> {
        if self.stage != Stage::Shop() {
            return Err(GameError::InvalidStage);
        }
        let offer = self
            .shop
            .voucher_offer(&voucher)
            .cloned()
            .ok_or(GameError::NoVoucherMatch)?;
        if offer.owned || self.vouchers.has(voucher) {
            return Err(GameError::VoucherAlreadyRedeemed);
        }
        // Vouchers are exempt from Clearance Sale / Liquidation (and from
        // free offers unless the client explicitly zeroed the price).
        let cost = offer.effective_cost(0);
        if cost > self.money {
            return Err(GameError::InvalidBalance);
        }
        self.shop.buy_voucher(&voucher)?;
        self.money -= cost;
        self.vouchers.redeem(voucher);
        self.backend.on_voucher_bought(&voucher);
        self.apply_voucher(voucher);
        Ok(())
    }

    /// The parts of a voucher that aren't derived from the redeemed set on
    /// demand (see `voucher.rs`) — one-shot changes to live game state.
    fn apply_voucher(&mut self, voucher: Voucher) {
        // "-1 Ante" (Hieroglyph/Petroglyph): the run steps back an ante,
        // making every remaining blind easier but adding a round.
        if Vouchers::lowers_ante(voucher) {
            if let Some(prev) = self.ante_current.prev() {
                self.ante_current = prev;
                self.debuffed_cards.clear();
            }
        }
        // Reroll discounts apply to the shop the player is standing in,
        // not just the next one.
        if matches!(voucher, Voucher::RerollSurplus | Voucher::RerollGlut) {
            self.reroll_cost = self.reroll_cost.saturating_sub(2);
        }
        // Overstock widens the current shop immediately: top up the new
        // slots rather than making the player wait for the next round.
        if matches!(voucher, Voucher::Overstock | Voucher::OverstockPlus) {
            let planetarium = self.planetarium.clone();
            let mut held = self.consumables.clone();
            held.extend(self.shop.consumables.iter().map(|offer| offer.item.clone()));
            let mut held_jokers = self.jokers.clone();
            held_jokers.extend(self.shop.jokers.iter().map(|offer| offer.item.clone()));
            let vouchers = self.vouchers.clone();
            let ctx = self.shop_context(&planetarium, &held, &held_jokers, &vouchers);
            self.shop.top_up_cards(&ctx, &mut self.backend);
        }
    }

    pub(crate) fn buy_playing_card(&mut self, card: Card) -> Result<(), GameError> {
        if self.stage != Stage::Shop() {
            return Err(GameError::InvalidStage);
        }
        if self.deck.len() + self.available.cards().len() + self.discarded.len()
            >= self.config.deck_max
        {
            return Err(GameError::NoAvailableSlot);
        }
        let cost = self
            .shop
            .card_offer(&card)
            .map(|offer| offer.effective_cost(self.vouchers.discount_pct()))
            .ok_or(GameError::NoCardMatch)?;
        self.ensure_affordable(cost)?;
        let bought = self.shop.buy_card(&card)?;
        self.spend(cost)?;
        self.add_card_to_deck(bought);
        Ok(())
    }

    pub(crate) fn use_consumable(&mut self, consumable: Consumable) -> Result<(), GameError> {
        if matches!(
            self.stage,
            Stage::End(_) | Stage::TarotHand(_) | Stage::SpectralHand(_) | Stage::PackOpen()
        ) {
            return Err(GameError::InvalidAction);
        }
        // Validate selection before removal so the consumable is not lost on error.
        // Hand-touching Tarot/Spectral can only be used while a real hand exists
        // (during Blind), a held consumable never draws a substitute hand from the deck.
        if let Consumable::Tarot(t) = &consumable {
            if t.requires_hand() {
                if !self.stage.is_blind() {
                    return Err(GameError::InvalidAction);
                }
                let selected_count = self.available.selected().len();
                if selected_count < t.min_targets() || selected_count > t.max_targets() {
                    return Err(GameError::InvalidAction);
                }
            }
        }
        if let Consumable::Spectral(s) = &consumable {
            if s.requires_hand() {
                if !self.stage.is_blind() {
                    return Err(GameError::InvalidAction);
                }
                let selected_count = self.available.selected().len();
                if selected_count < s.min_targets() || selected_count > s.max_targets() {
                    return Err(GameError::InvalidAction);
                }
            }
        }
        let normal = self.consumables.iter().position(|c| c == &consumable);
        if let Some(i) = normal {
            self.consumables.remove(i);
        } else if let Some(i) = self
            .negative_consumables
            .iter()
            .position(|c| c == &consumable)
        {
            self.negative_consumables.remove(i);
        } else {
            return Err(GameError::InvalidAction);
        }
        match consumable {
            Consumable::Planet(planet) => {
                self.planetarium.level_up(planet.hand_rank());
                self.last_consumable_used = Some(Consumable::Planet(planet));
            }
            Consumable::Tarot(t) => {
                t.apply(self)?;
                if t != Tarot::Fool {
                    self.last_consumable_used = Some(Consumable::Tarot(t));
                }
            }
            Consumable::Spectral(s) => {
                // Fool only ever copies the last Tarot or Planet used, never a Spectral.
                s.apply(self)?;
            }
        }
        match &consumable {
            Consumable::Planet(planet) => {
                self.planets_used.insert(*planet);
            }
            Consumable::Tarot(_) => {
                self.tarots_used += 1;
            }
            Consumable::Spectral(_) => {}
        }
        self.emit(GameEvent::ConsumableUsed(consumable));
        Ok(())
    }

    pub(crate) fn apply_tarot(&mut self) -> Result<(), GameError> {
        let Stage::TarotHand(t) = self.stage else {
            return Err(GameError::InvalidStage);
        };
        let prev = self
            .tarot_prev_stage
            .take()
            .ok_or(GameError::InvalidStage)?;
        let selected_count = self.available.selected().len();
        if selected_count < t.min_targets() || selected_count > t.max_targets() {
            self.tarot_prev_stage = Some(prev);
            return Err(GameError::InvalidAction);
        }
        t.apply(self)?;
        if t != Tarot::Fool {
            self.last_consumable_used = Some(Consumable::Tarot(t));
        }
        self.stage = prev;
        // Only reachable via a pack pick now, finish_pack handles hand cleanup
        if prev.is_pack_open() {
            if let Some(ref mut state) = self.open_pack {
                state.picks_remaining = state.picks_remaining.saturating_sub(1);
            }
            let done = self
                .open_pack
                .as_ref()
                .is_some_and(|s| s.picks_remaining == 0);
            if done {
                self.finish_pack();
            }
        }
        Ok(())
    }

    pub(crate) fn apply_spectral(&mut self) -> Result<(), GameError> {
        let Stage::SpectralHand(s) = self.stage else {
            return Err(GameError::InvalidStage);
        };
        let prev = self
            .spectral_prev_stage
            .take()
            .ok_or(GameError::InvalidStage)?;
        let selected_count = self.available.selected().len();
        if selected_count < s.min_targets() || selected_count > s.max_targets() {
            self.spectral_prev_stage = Some(prev);
            return Err(GameError::InvalidAction);
        }
        // Fool only ever copies the last Tarot or Planet used, never a Spectral.
        s.apply(self)?;
        self.stage = prev;
        // Only reachable via a pack pick now; finish_pack handles hand cleanup
        if prev.is_pack_open() {
            if let Some(ref mut state) = self.open_pack {
                state.picks_remaining = state.picks_remaining.saturating_sub(1);
            }
            let done = self
                .open_pack
                .as_ref()
                .is_some_and(|s| s.picks_remaining == 0);
            if done {
                self.finish_pack();
            }
        }
        Ok(())
    }

    pub(crate) fn buy_pack(&mut self, pack: Pack) -> Result<(), GameError> {
        if self.stage != Stage::Shop() {
            return Err(GameError::InvalidStage);
        }
        let offer = self
            .shop
            .pack_offer(&pack)
            .cloned()
            .ok_or(GameError::InvalidAction)?;
        let cost = if self.has_astronomer() && pack.category == PackCategory::Celestial {
            0
        } else {
            offer.effective_cost(self.vouchers.discount_pct())
        };
        self.ensure_affordable(cost)?;
        self.shop.buy_pack(&pack)?;
        self.spend(cost)?;

        // Arcana/Spectral packs draw a hand for the player to apply targeted
        // tarots/spectrals against
        if matches!(pack.category, PackCategory::Arcana | PackCategory::Spectral) {
            self.draw(self.hand_size());
        }

        self.open_pack = Some(OpenPackState {
            picks_remaining: pack.picks_allowed(),
            description: pack.description(),
            contents: pack.contents,
        });
        self.stage = Stage::PackOpen();
        self.emit(GameEvent::PackOpened);
        Ok(())
    }

    pub(crate) fn pick_pack_card(&mut self, content: PackContent) -> Result<(), GameError> {
        if self.stage != Stage::PackOpen() {
            return Err(GameError::InvalidStage);
        }

        // Remove the chosen content from the pack
        {
            let state = self.open_pack.as_mut().ok_or(GameError::InvalidAction)?;
            let pos = state
                .contents
                .iter()
                .position(|c| c == &content)
                .ok_or(GameError::InvalidAction)?;
            state.contents.remove(pos);
        }

        // Targeting tarots enter TarotHand; picks_remaining decremented later in apply_tarot
        if let PackContent::Tarot(t) = &content {
            if t.requires_targets() {
                self.tarot_prev_stage = Some(Stage::PackOpen());
                self.stage = Stage::TarotHand(*t);
                return Ok(());
            }
        }
        // Targeting spectrals enter SpectralHand; picks_remaining decremented later in apply_spectral
        if let PackContent::Spectral(s) = &content {
            if s.requires_targets() {
                self.spectral_prev_stage = Some(Stage::PackOpen());
                self.stage = Stage::SpectralHand(*s);
                return Ok(());
            }
        }

        match content {
            PackContent::Tarot(t) => {
                t.apply(self)?;
            }
            PackContent::Planet(p) => {
                self.planetarium.level_up(p.hand_rank());
            }
            PackContent::Joker(mut j) => {
                if j.edition() == Edition::Negative {
                    self.config.joker_slots =
                        (self.config.joker_slots + 1).min(self.config.joker_slots_max);
                }
                if self.jokers.len() >= self.joker_slots() {
                    return Err(GameError::NoAvailableSlot);
                }
                initialize_new_joker(&mut j);
                self.jokers.push(j);
                self.effect_registry
                    .register_jokers(self.jokers.clone(), &self.clone());
            }
            PackContent::PlayingCard(c) => {
                self.add_card_to_deck(c);
            }
            PackContent::Spectral(s) => {
                s.apply(self)?;
            }
        }

        if let Some(ref mut state) = self.open_pack {
            state.picks_remaining = state.picks_remaining.saturating_sub(1);
        }

        let done = self
            .open_pack
            .as_ref()
            .is_some_and(|s| s.picks_remaining == 0);
        if done {
            self.finish_pack();
        }
        Ok(())
    }

    pub(crate) fn skip_pack(&mut self) -> Result<(), GameError> {
        if self.stage != Stage::PackOpen() {
            return Err(GameError::InvalidStage);
        }
        self.packs_skipped += 1;
        self.emit(GameEvent::PackSkipped);
        self.finish_pack();
        Ok(())
    }

    fn finish_pack(&mut self) {
        // Return any drawn hand (Arcana packs draw cards for tarot targeting)
        if !self.available.cards().is_empty() {
            let cards = self.available.cards();
            self.available.empty();
            self.deck.extend(cards);
            self.backend.shuffle_deck(&mut self.deck);
        }
        self.open_pack = None;
        self.stage = Stage::Shop();
    }

    fn select_blind(&mut self, blind: Blind) -> Result<(), GameError> {
        // can only set blind if stage is pre blind
        if self.stage != Stage::PreBlind() {
            return Err(GameError::InvalidStage);
        }
        // provided blind must be expected next blind
        let expected = self.next_blind();
        if blind != expected {
            return Err(GameError::InvalidBlind);
        }
        self.blind = Some(blind);
        self.blind_on_deck = None;
        self.stage = Stage::Blind(blind);
        if blind == Blind::Boss {
            // The Ox compares against the most-played type as it stood when the
            // boss was selected, so snapshot before this round's plays.
            self.boss_start_most_played_hand = Some(self.most_played_hand_rank());
            // Amber Acorn flips every Joker face down and shuffles the lineup
            // at blind start. The player keeps the Joker set but not the
            // positions.
            if self.active_boss() == Some(BossBlind::AmberAcorn) {
                self.apply_amber_acorn();
            }
        }
        // Per-round resources are set here, at the start of the round, not
        // only in `clear_blind` at the end of the previous one — anything
        // bought in the shop in between (Grabber, Wasteful, Hieroglyph...)
        // has to count for the round it was bought for.
        self.plays = self.plays_per_round();
        self.discards_remaining = self.discards_per_round();
        // The Needle cancels the round's hand total down to a single play.
        // `plays_per_round` keeps the modifier-adjusted value for the rest of
        // the engine; the client only zeroes the round's own counter.
        if self.active_boss() == Some(BossBlind::Needle) {
            self.plays = 1;
        }
        // The Water zeroes the client's discards_left at blind start.
        if self.active_boss() == Some(BossBlind::Water) {
            self.discards_remaining = 0;
        }
        self.hands_played_this_round = 0;
        self.deal();
        self.check_out_of_cards();
        self.emit(GameEvent::BlindSelected(blind));
        Ok(())
    }

    fn skip_blind(&mut self, blind: Blind) -> Result<(), GameError> {
        if self.stage != Stage::PreBlind() {
            return Err(GameError::InvalidStage);
        }
        if blind == Blind::Boss {
            return Err(GameError::InvalidBlind);
        }
        if blind != self.next_blind() {
            return Err(GameError::InvalidBlind);
        }
        self.blind = Some(blind);
        self.blind_on_deck = None;
        self.stage = Stage::PreBlind();
        self.skips += 1;
        let tag = self
            .skip_tag(blind)
            .expect("blind is not Boss, checked above");
        let mut instance = TagInstance::new(tag);
        // A skip-generated Orbital has no client ability to copy. Freeze the
        // hand currently shown as the tag target; the live import supplies
        // the real target when the client exposes it.
        if tag == Tag::Orbital {
            instance.orbital_hand = Some(self.most_played_hand_rank());
        }
        self.add_tag(instance);
        Ok(())
    }

    fn draw_ante_tags(&mut self) {
        let (small, big) = self.backend.draw_ante_tags();
        self.small_blind_tag = small;
        self.big_blind_tag = big;
    }

    fn draw_ante_boss(&mut self) {
        self.current_boss = Some(self.backend.draw_boss(self.ante_current.as_i32()));
    }

    pub fn skip_tag(&self, blind: Blind) -> Option<Tag> {
        match blind {
            Blind::Small => Some(self.small_blind_tag),
            Blind::Big => Some(self.big_blind_tag),
            Blind::Boss => None,
        }
    }

    fn next_round(&mut self) -> Result<(), GameError> {
        self.stage = Stage::PreBlind();
        self.round += 1;
        self.rerolls_this_shop = 0;
        self.blind_on_deck = None;
        self.emit(GameEvent::ShopEnd);
        Ok(())
    }

    // Returns true if should clear blind after, false if not.
    pub(crate) fn handle_score(&mut self, score: f64) -> Result<bool, GameError> {
        // can only handle score if stage is blind
        if !self.stage.is_blind() {
            return Err(GameError::InvalidStage);
        }

        self.score += score;
        let required = self.required_score();

        // blind not passed
        if self.score < required {
            // no more hands to play -> lose unless Mr. Bones saves us
            if self.plays == 0 {
                if !self.try_mr_bones() {
                    self.stage = Stage::End(End::Lose);
                    return Ok(false);
                }
            } else {
                // more hands to play, carry on
                return Ok(false);
            }
        }

        let blind = self.blind.expect("stage is blind");
        self.last_score = self.score;

        // score exceeds blind (blind passed).
        // handle reward then progress to next stage.
        let reward = self.calc_reward(blind)?;
        self.reward = reward;

        // passed boss blind, either win or progress ante
        if blind == Blind::Boss {
            self.bosses_defeated += 1;
            self.emit(GameEvent::BossDefeated);
            if let Some(ante_next) = self.ante_current.next(self.ante_end) {
                self.ante_current = ante_next;
                self.blind = None;
                self.debuffed_cards.clear();
                self.hidden_cards.clear();
                self.reveal_hidden_jokers();
                self.set_debuffed_jokers(HashSet::new());
                self.played_this_ante.clear();
                self.boss_start_most_played_hand = None;
                self.boss_disabled_by_luchador = false;
                self.boss_disabled_by_sale = false;
                self.forced_card_id = None;
                self.draw_ante_tags();
                self.draw_ante_boss();
            } else {
                self.stage = Stage::End(End::Win);
                return Ok(false);
            }
        };

        // finish blind, proceed to post blind
        self.stage = Stage::PostBlind();
        Ok(true)
    }

    fn select_ids(&mut self, ids: &[usize]) -> Result<(), GameError> {
        let hand = self.available.cards();
        let existing: HashSet<usize> = hand.iter().map(|card| card.id).collect();
        if ids.iter().any(|id| !existing.contains(id)) {
            return Err(GameError::InvalidAction);
        }
        let selected: HashSet<usize> = ids.iter().copied().collect();
        self.available = Available::from_cards(
            hand.into_iter()
                .map(|card| (card, selected.contains(&card.id)))
                .collect(),
        );
        Ok(())
    }

    /// Mirror the client's `play`/`discard` click loop, which clears the
    /// highlight but keeps Cerulean Bell's forced card selected.
    fn select_live_ids(&mut self, ids: &[usize]) -> Result<(), GameError> {
        let mut ids = ids.to_vec();
        if let Some(forced) = self.forced_card_id {
            if self.available.cards().iter().any(|card| card.id == forced) {
                if !ids.contains(&forced) {
                    ids.push(forced);
                }
                if ids.len() > self.config.selected_max {
                    return Err(GameError::InvalidAction);
                }
            }
        }
        self.select_ids(&ids)
    }

    /// Replace the whole hand selection with the cards at `indices`, which are
    /// 0-based positions in `available.cards()`.
    ///
    /// This is the simulator twin of the client's tarot/spectral target loop:
    /// existing highlights are cleared and each listed position is selected.
    /// Duplicate or out-of-range positions are rejected. The selection is
    /// exact — unlike `select_live_ids`, it does not re-add Cerulean Bell's
    /// forced card, because the client's target endpoints replace the
    /// highlight wholesale rather than merging it.
    pub fn select_hand_indices(&mut self, indices: &[usize]) -> Result<(), GameError> {
        let hand = self.available.cards();
        let mut selected = vec![false; hand.len()];
        for &index in indices {
            let flag = selected.get_mut(index).ok_or(GameError::InvalidAction)?;
            if *flag {
                return Err(GameError::InvalidAction);
            }
            *flag = true;
        }
        self.available = Available::from_cards(hand.into_iter().zip(selected).collect());
        Ok(())
    }

    /// Clear every hand selection, keeping the cards and their order. Used
    /// after a tarot/spectral consumes its targets.
    pub fn clear_hand_selection(&mut self) {
        let hand = self.available.cards();
        self.available =
            Available::from_cards(hand.into_iter().map(|card| (card, false)).collect());
    }

    /// Replay an action taken in the live client. Card ids are the parsed
    /// client ids, so both games must have been built from the same state.
    pub fn apply_live_action(&mut self, action: LiveAction) -> Result<(), GameError> {
        match action {
            LiveAction::SelectNextBlind => {
                let next = self.next_blind();
                self.select_blind(next)
            }
            LiveAction::Play(ids) => {
                self.select_live_ids(&ids)?;
                self.play_selected()
            }
            LiveAction::Discard(ids) => {
                self.select_live_ids(&ids)?;
                self.discard_selected()
            }
            LiveAction::CashOut => self.cashout(),
            LiveAction::NextRound => self.next_round(),
            LiveAction::SellJoker(index) => self.sell_joker(index),
            LiveAction::UseConsumable(index) => {
                let consumable = *self
                    .consumables
                    .get(index)
                    .ok_or(GameError::InvalidAction)?;
                self.use_consumable(consumable)
            }
            LiveAction::Reroll => self.reroll(),
            LiveAction::SkipPack => self.skip_pack(),
        }
    }

    pub fn handle_action(&mut self, action: Action) -> Result<(), GameError> {
        self.action_history.push(action.clone());
        match action {
            Action::SelectCard(card) => {
                if self.stage.is_blind() {
                    self.select_card(card)
                } else if let Stage::TarotHand(t) = self.stage {
                    if self.available.selected().len() >= t.max_targets() {
                        return Err(GameError::InvalidAction);
                    }
                    self.select_card(card)
                } else if let Stage::SpectralHand(s) = self.stage {
                    if self.available.selected().len() >= s.max_targets() {
                        return Err(GameError::InvalidAction);
                    }
                    self.select_card(card)
                } else {
                    Err(GameError::InvalidAction)
                }
            }
            Action::DeselectCard(card) => {
                if self.stage.is_blind()
                    || matches!(self.stage, Stage::TarotHand(_) | Stage::SpectralHand(_))
                {
                    // The client refuses to deselect Cerulean Bell's forced
                    // card while it is in the hand.
                    if self.forced_card_id == Some(card.id)
                        && self.available.cards().iter().any(|held| held.id == card.id)
                    {
                        Ok(())
                    } else {
                        self.available.deselect_card(card)
                    }
                } else {
                    Err(GameError::InvalidAction)
                }
            }
            Action::Play() => match self.stage.is_blind() {
                true => self.play_selected(),
                false => Err(GameError::InvalidAction),
            },
            Action::Discard() => match self.stage.is_blind() {
                true => self.discard_selected(),
                false => Err(GameError::InvalidAction),
            },
            Action::MoveCard(dir, card) => {
                if self.stage.is_blind()
                    || matches!(self.stage, Stage::TarotHand(_) | Stage::SpectralHand(_))
                {
                    self.move_card(dir, card)
                } else {
                    Err(GameError::InvalidAction)
                }
            }
            Action::CashOut(_reward) => match self.stage {
                Stage::PostBlind() => self.cashout(),
                _ => Err(GameError::InvalidAction),
            },
            Action::BuyJoker(joker) => match self.stage {
                Stage::Shop() => self.buy_joker(joker),
                _ => Err(GameError::InvalidAction),
            },
            Action::BuyConsumable(consumable) => match self.stage {
                Stage::Shop() => self.buy_consumable(consumable),
                _ => Err(GameError::InvalidAction),
            },
            Action::BuyVoucher(voucher) => match self.stage {
                Stage::Shop() => self.buy_voucher(voucher),
                _ => Err(GameError::InvalidAction),
            },
            Action::BuyPlayingCard(card) => match self.stage {
                Stage::Shop() => self.buy_playing_card(card),
                _ => Err(GameError::InvalidAction),
            },
            Action::UseConsumable(consumable) => self.use_consumable(consumable),
            Action::NextRound() => match self.stage {
                Stage::Shop() => self.next_round(),
                _ => Err(GameError::InvalidAction),
            },
            Action::SelectBlind(blind) => match self.stage {
                Stage::PreBlind() => self.select_blind(blind),
                _ => Err(GameError::InvalidAction),
            },
            Action::SkipBlind(blind) => match self.stage {
                Stage::PreBlind() => self.skip_blind(blind),
                _ => Err(GameError::InvalidAction),
            },
            Action::ApplyTarot() => self.apply_tarot(),
            Action::ApplySpectral() => self.apply_spectral(),
            Action::SellJoker(idx) => self.sell_joker(idx),
            Action::SellConsumable(idx) => self.sell_consumable(idx),
            Action::BuyPack(pack) => match self.stage {
                Stage::Shop() => self.buy_pack(pack),
                _ => Err(GameError::InvalidStage),
            },
            Action::PickPackCard(content) => match self.stage {
                Stage::PackOpen() => self.pick_pack_card(content),
                _ => Err(GameError::InvalidStage),
            },
            Action::SortHand(sort_by) => {
                if self.stage.is_blind() {
                    self.available.sort(sort_by);
                    Ok(())
                } else {
                    Err(GameError::InvalidAction)
                }
            }
            Action::SkipPack() => match self.stage {
                Stage::PackOpen() => self.skip_pack(),
                _ => Err(GameError::InvalidStage),
            },
            Action::Reroll() => match self.stage {
                Stage::Shop() => self.reroll(),
                _ => Err(GameError::InvalidAction),
            },
        }
    }

    pub fn handle_action_index(&mut self, index: usize) -> Result<(), GameError> {
        let space = self.gen_action_space();
        let action = space.to_action(index, self)?;
        self.handle_action(action)
    }
}

impl fmt::Display for Game {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        let hand_str: String = self
            .available
            .cards_and_selected()
            .iter()
            .map(|(c, sel)| {
                if *sel {
                    format!("[{}]", card_display(c))
                } else {
                    card_display(c)
                }
            })
            .collect::<Vec<_>>()
            .join(" ");
        writeln!(f, "hand: {}", hand_str)?;
        writeln!(f, "discard pile: {}", self.discarded.len())?;
        let deck_cards = self.deck.cards();
        let modified: Vec<String> = deck_cards
            .iter()
            .filter(|c| c.enhancement.is_some() || c.edition != Edition::Base || c.seal.is_some())
            .map(card_display)
            .collect();
        if modified.is_empty() {
            writeln!(f, "deck: {}", deck_cards.len())?;
        } else {
            writeln!(
                f,
                "deck: {} ({} modified: {})",
                deck_cards.len(),
                modified.len(),
                modified.join(" ")
            )?;
        }
        if self.jokers.is_empty() {
            writeln!(f, "jokers: (none)")?;
        } else {
            writeln!(f, "jokers:")?;
            for j in self.jokers.clone() {
                writeln!(f, "  {}", joker_display(&j))?;
            }
        }
        if self.consumables.is_empty() {
            writeln!(f, "consumables: (none)")?;
        } else {
            let parts: Vec<String> = self
                .consumables
                .iter()
                .map(|c| format!("[{}] {}", c.type_label(), c.name()))
                .collect();
            writeln!(f, "consumables: {}", parts.join(", "))?;
        }
        if self.vouchers.is_empty() {
            writeln!(f, "vouchers: (none)")?;
        } else {
            let names: Vec<&str> = self.vouchers.owned().iter().map(|v| v.name()).collect();
            writeln!(f, "vouchers: {}", names.join(", "))?;
        }
        writeln!(f, "planetarium: {}", self.planetarium)?;
        writeln!(f, "stage: {:?}", self.stage)?;
        writeln!(f, "ante: {:?}", self.ante_current)?;
        writeln!(f, "blind: {:?}", self.blind)?;
        writeln!(f, "round: {}", self.round)?;
        writeln!(f, "hands remaining: {}", self.plays)?;
        writeln!(f, "discards remaining: {}", self.discards())?;
        writeln!(f, "money: {}", self.money)?;
        if matches!(self.stage, Stage::Blind(_)) {
            writeln!(
                f,
                "score: {}  target: {}",
                self.score,
                self.required_score()
            )
        } else {
            writeln!(f, "score: {}", self.score)
        }
    }
}

fn initialize_new_joker(joker: &mut Jokers) {
    let mut state = joker.state();
    match joker {
        // Seltzer starts with 10 hands of retrigger.
        Jokers::Seltzer(_) if state.counter == 0.0 => state.counter = 10.0,
        Jokers::GreenJoker(_) => state.aux = 1.0,
        Jokers::LoyaltyCard(_) => {
            state.counter = 5.0;
            state.aux = 5.0;
        }
        Jokers::Runner(_) => state.aux = 15.0,
        Jokers::IceCream(_) => {
            state.counter = 100.0;
            state.aux = 5.0;
        }
        Jokers::SquareJoker(_) => state.aux = 4.0,
        Jokers::Popcorn(_) => {
            state.counter = 20.0;
            state.aux = 4.0;
        }
        Jokers::FlashCard(_) => state.aux = 2.0,
        Jokers::RedCard(_) => state.aux = 3.0,
        Jokers::FortuneTeller(_) => state.aux = 1.0,
        Jokers::Constellation(_) => {
            state.counter = 1.0;
            state.aux = 0.1;
        }
        Jokers::Hologram(_) => {
            state.counter = 1.0;
            state.aux = 0.25;
        }
        Jokers::Vampire(_) => {
            state.counter = 1.0;
            state.aux = 0.1;
        }
        Jokers::GlassJoker(_) => {
            state.counter = 1.0;
            state.aux = 0.75;
        }
        Jokers::Canio(_) => {
            state.counter = 1.0;
            state.aux = 1.0;
        }
        Jokers::LuckyCat(_) => {
            state.counter = 1.0;
            state.aux = 0.25;
        }
        Jokers::Ramen(_) => {
            state.counter = 2.0;
            state.aux = 0.01;
        }
        Jokers::Campfire(_) => {
            state.counter = 1.0;
            state.aux = 0.25;
        }
        Jokers::TurtleBean(_) => {
            state.counter = 5.0;
            state.aux = 1.0;
        }
        Jokers::Castle(_) => state.aux = 3.0,
        Jokers::AncientJoker(_) => state.aux = 1.5,
        Jokers::TheIdol(_) => state.aux = 2.0,
        Jokers::ToDoList(_) => state.counter = 4.0,
        Jokers::Egg(_) => state.aux = 3.0,
        Jokers::GiftCard(_) => state.aux = 1.0,
        Jokers::Cloud9(_) => state.aux = 1.0,
        Jokers::Rocket(_) => {
            state.counter = 1.0;
            state.aux = 2.0;
        }
        Jokers::ToTheMoon(_) => state.aux = 1.0,
        Jokers::GoldenJoker(_) => state.aux = 4.0,
        Jokers::DelayedGratification(_) => state.aux = 2.0,
        Jokers::Satellite(_) => state.aux = 1.0,
        Jokers::GrosMichel(_) => state.aux = 15.0,
        Jokers::Cavendish(_) => state.aux = 3.0,
        Jokers::InvisibleJoker(_) => state.aux = 2.0,
        Jokers::MarbleJoker(_) => state.aux = 1.0,
        Jokers::Burglar(_) => state.aux = 3.0,
        Jokers::RiffRaff(_) => state.aux = 2.0,
        Jokers::EightBall(_) => state.aux = 4.0,
        Jokers::SpaceJoker(_) => state.aux = 4.0,
        Jokers::Vagabond(_) => state.aux = 4.0,
        Jokers::BurntJoker(_) => state.aux = 4.0,
        Jokers::Hiker(_) => state.aux = 5.0,
        Jokers::Madness(_) => {
            state.counter = 1.0;
            state.aux = 0.5;
        }
        _ => {}
    }
    joker.set_state(state);
}

impl Default for Game {
    fn default() -> Self {
        Self::new(Config::default())
    }
}

#[cfg(feature = "serde")]
impl Game {
    pub fn to_json(&self) -> Result<String, serde_json::Error> {
        serde_json::to_string(self)
    }

    pub fn from_json(s: &str) -> Result<Self, serde_json::Error> {
        let mut game: Self = serde_json::from_str(s)?;
        let jokers = game.jokers.clone();
        game.effect_registry.register_jokers(jokers, &game.clone());

        // Deserializing doesn't allocate ids, so Card::new() calls after this
        // point would otherwise collide with ids already present in `game`.
        let max_id = game
            .deck
            .cards()
            .iter()
            .chain(game.available.cards().iter())
            .chain(game.discarded.iter())
            .map(|c| c.id)
            .max();
        if let Some(max_id) = max_id {
            crate::card::ensure_id_counter_past(max_id);
        }

        // Same fixup for joker instance ids, minted ones sit in `game.jokers`
        // and `game.shop.jokers`, and 0 means "never minted" so it's excluded.
        let max_joker_id = game
            .jokers
            .iter()
            .chain(game.shop.jokers.iter().map(|offer| &offer.item))
            .map(|j| j.instance_id())
            .filter(|&id| id > 0)
            .max();
        if game.current_boss.is_none() {
            game.draw_ante_boss();
        }

        if let Some(max_joker_id) = max_joker_id {
            crate::joker::ensure_joker_id_counter_past(max_joker_id);
        }

        Ok(game)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::card::{Suit, Value};
    use crate::joker::{
        Bloodstone, Bootstraps, Brainstorm, Bull, BusinessCard, Juggler, LuckyCat, Misprint,
        ReservedParking, SockAndBuskin, SpaceJoker, TheJoker,
    };

    #[test]
    fn test_real_rng_mode_matches_balatro_seed_reference() {
        use crate::pack::PackSize;

        let config = Config {
            rng_mode: RngMode::Real,
            seed_str: Some("TEST".to_string()),
            ..Config::default()
        };
        let mut g = Game::new(config);

        let planetarium = g.planetarium.clone();
        let vouchers = Vouchers::new();
        let ctx = ShopContext::for_test(&planetarium, &vouchers, 1);
        g.shop.refresh(&ctx, &mut g.backend);

        assert_eq!(g.shop.jokers.len(), 1);
        assert_eq!(g.shop.jokers[0].name(), "Ice Cream");
        assert_eq!(g.shop.consumables.len(), 1);
        assert_eq!(g.shop.consumables[0].name(), "Strength");

        assert_eq!(g.shop.packs.len(), 2);

        assert_eq!(g.shop.packs[0].category, PackCategory::Buffoon);
        assert_eq!(g.shop.packs[0].size, PackSize::Normal);
        let p1_contents: Vec<String> = g.shop.packs[0].contents.iter().map(|c| c.name()).collect();
        assert_eq!(p1_contents, vec!["Baseball Card", "Drunkard"]);

        assert_eq!(g.shop.packs[1].category, PackCategory::Spectral);
        assert_eq!(g.shop.packs[1].size, PackSize::Normal);
        let p2_contents: Vec<String> = g.shop.packs[1].contents.iter().map(|c| c.name()).collect();
        assert_eq!(p2_contents, vec!["Medium", "Wraith"]);
    }

    // `cargo run -p balatro-seed --bin explore -- TEST --ante 1` reports
    // `Boss: The Goad` for this seed, but `RealBackend::draw_boss` doesn't
    // match it (yet).
    // TODO: Fix min ante for real rng boss gen
    #[test]
    fn test_real_rng_mode_draw_boss_reaches_instance() {
        let config = Config {
            rng_mode: RngMode::Real,
            seed_str: Some("TEST".to_string()),
            ..Config::default()
        };
        let g = Game::new(config);
        assert_eq!(g.current_boss, Some(BossBlind::Flint));
    }

    // Same seed through two independent `Game`s: proves `RngMode::Real`
    // stays deterministic as antes advance.
    #[test]
    fn test_real_rng_mode_is_deterministic_across_antes() {
        use crate::pack::PackSize;

        fn run() -> Vec<(Vec<String>, Vec<String>, Vec<(PackCategory, PackSize)>)> {
            let config = Config {
                rng_mode: RngMode::Real,
                seed_str: Some("TEST".to_string()),
                ..Config::default()
            };
            let mut g = Game::new(config);
            let planetarium = g.planetarium.clone();
            let mut antes = Vec::new();
            for ante in 1..=4 {
                let vouchers = Vouchers::new();
                let ctx = ShopContext::for_test(&planetarium, &vouchers, ante);
                g.shop.refresh(&ctx, &mut g.backend);
                let jokers: Vec<String> =
                    g.shop.jokers.iter().map(|j| j.name().to_string()).collect();
                let consumables: Vec<String> = g
                    .shop
                    .consumables
                    .iter()
                    .map(|c| c.name().to_string())
                    .collect();
                let packs = vec![
                    (g.shop.packs[0].category, g.shop.packs[0].size),
                    (g.shop.packs[1].category, g.shop.packs[1].size),
                ];
                antes.push((jokers, consumables, packs));
            }
            antes
        }

        assert_eq!(
            run(),
            run(),
            "same seed must produce the same draws across every ante"
        );
    }

    // Buys the real shop joker, then refreshes many times: proves
    // on_joker_bought reached the live Instance's lock table.
    #[test]
    fn test_real_rng_mode_excludes_bought_joker_from_future_draws() {
        let config = Config {
            rng_mode: RngMode::Real,
            seed_str: Some("TEST".to_string()),
            ..Config::default()
        };
        let mut g = Game::new(config);
        g.stage = Stage::Shop();
        g.money = 1000;

        let planetarium = g.planetarium.clone();
        let vouchers = Vouchers::new();
        let ctx = ShopContext::for_test(&planetarium, &vouchers, 1);
        g.shop.refresh(&ctx, &mut g.backend);
        let bought = g.shop.jokers[0].item.clone();
        g.buy_joker(bought.clone()).expect("buy joker");

        for ante in 1..=50 {
            let vouchers = Vouchers::new();
            let held_jokers = g.jokers.clone();
            let ctx = ShopContext {
                held_jokers: &held_jokers,
                ..ShopContext::for_test(&planetarium, &vouchers, ante)
            };
            g.shop.refresh(&ctx, &mut g.backend);
            assert!(
                g.shop
                    .jokers
                    .iter()
                    .all(|j| std::mem::discriminant(&j.item) != std::mem::discriminant(&bought)),
                "bought joker {} reappeared in shop while still owned (ante {ante})",
                bought.name()
            );
        }
    }

    // Mirror of the test above: selling should make the joker drawable
    // again. Probabilistic — enough draws that reappearance is near-certain.
    #[test]
    fn test_real_rng_mode_sold_joker_becomes_drawable_again() {
        let config = Config {
            rng_mode: RngMode::Real,
            seed_str: Some("TEST".to_string()),
            ..Config::default()
        };
        let mut g = Game::new(config);
        g.stage = Stage::Shop();
        g.money = 1000;

        let planetarium = g.planetarium.clone();
        let vouchers = Vouchers::new();
        let ctx = ShopContext::for_test(&planetarium, &vouchers, 1);
        g.shop.refresh(&ctx, &mut g.backend);
        let bought = g.shop.jokers[0].item.clone();
        g.buy_joker(bought.clone()).expect("buy joker");
        g.sell_joker(0).expect("sell joker");

        let mut reappeared = false;
        for ante in 1..=500 {
            let ctx = ShopContext::for_test(&planetarium, &vouchers, ante);
            g.shop.refresh(&ctx, &mut g.backend);
            if g.shop
                .jokers
                .iter()
                .any(|j| std::mem::discriminant(&j.item) == std::mem::discriminant(&bought))
            {
                reappeared = true;
                break;
            }
        }
        assert!(
            reappeared,
            "sold joker {} never reappeared across 500 draws",
            bought.name()
        );
    }

    #[test]
    fn test_constructor() {
        let g = Game::default();
        assert_eq!(g.available.cards().len(), 0);
        assert_eq!(g.deck.len(), 52);
        assert_eq!(g.mult, 0.0);
    }

    #[test]
    fn test_deal() {
        let mut g = Game::default();
        g.deal();
        // deck should be 7 cards smaller than we started with
        assert_eq!(g.deck.len(), 52 - g.config.available);
        // should be 7 cards now available
        assert_eq!(g.available.cards().len(), g.config.available);
    }

    #[test]
    fn test_draw() {
        let mut g = Game::default();
        g.draw(1);
        assert_eq!(g.available.cards().len(), 1);
        assert_eq!(g.deck.len(), 52 - 1);
        g.draw(3);
        assert_eq!(g.available.cards().len(), 4);
        assert_eq!(g.deck.len(), 52 - 4);
    }
    #[test]
    fn test_discard() {
        let mut g = Game::default();
        g.deal();
        assert_eq!(g.available.cards().len(), g.config.available);
        assert_eq!(g.deck.len(), 52 - g.config.available);
        // select first 4 cards
        for c in g.available.cards()[0..5].to_vec() {
            g.select_card(c).unwrap();
        }
        let discard_res = g.discard_selected();
        assert!(discard_res.is_ok());
        // available should still be 7, we discarded then redrew to match
        assert_eq!(g.available.cards().len(), g.config.available);
        // deck is now smaller since we drew from it
        assert_eq!(g.deck.len(), 52 - g.config.available - 5);
    }

    #[test]
    fn test_discard_tracking() {
        let mut g = Game::default();
        g.start();
        g.stage = Stage::Blind(Blind::Small);
        g.blind = Some(Blind::Small);
        g.deal();

        let played_card = g.available.cards()[0];
        g.select_card(played_card).expect("can select");
        g.play_selected().expect("can play");

        let discarded_card = g.available.cards()[0];
        g.select_card(discarded_card).expect("can select");
        g.discard_selected().expect("can discard");

        // only the discarded card is counted, not the played one
        assert_eq!(g.total_cards_discarded, 1);

        // `discarded` (the deck-recycling pile) still has both - untouched
        assert!(g.discarded.iter().any(|c| c.id == played_card.id));
        assert!(g.discarded.iter().any(|c| c.id == discarded_card.id));

        g.clear_blind();
        // the run total does not reset
        assert_eq!(g.total_cards_discarded, 1);
    }

    #[test]
    fn test_calc_score() {
        let mut g = Game::default();
        let ace = Card::new(Value::Ace, Suit::Heart);
        let king = Card::new(Value::King, Suit::Diamond);
        let jack = Card::new(Value::Jack, Suit::Club);

        // Score [Ah, Kd, Jc]
        // High card (level 1) -> chips=5, mult=1
        // Played cards (1 ace) -> 11 chips
        // (5 + 11) * 1 = 16
        let cards = vec![ace, king, jack];
        let hand = SelectHand::new(cards).best_hand().unwrap();
        let score = g.calc_score(hand);
        assert_eq!(score, 16.0);

        // Score [Kd, Kd, Ah]
        // Pair (level 1) -> chips=10, mult=2
        // Played cards (2 kings) -> 10 + 10 == 20 chips
        // (10 + 20) * 2 = 60
        let cards = vec![king, king, ace];
        let hand = SelectHand::new(cards).best_hand().unwrap();
        let score = g.calc_score(hand);
        assert_eq!(score, 60.0);

        // Score [Ah, Ah, Ah, Kd]
        // Three of kind (level 1) -> chips=30, mult=3
        // Played cards (3 aces) -> 11 + 11 + 11 == 33 chips
        // (30 + 33) * 3 = 189
        let cards = vec![ace, ace, ace, king];
        let hand = SelectHand::new(cards).best_hand().unwrap();
        let score = g.calc_score(hand);
        assert_eq!(score, 189.0);

        // Score [Kd, Kd, Kd, Kd, Ah]
        // Four of kind (level 1) -> chips=60, mult=7
        // Played cards (4 kings) -> 10 + 10 + 10 + 10 == 40 chips
        // (60 + 40) * 7 = 700
        let cards = vec![king, king, king, king, ace];
        let hand = SelectHand::new(cards).best_hand().unwrap();
        let score = g.calc_score(hand);
        assert_eq!(score, 700.0);

        // Score [Jc, Jc, Jc, Jc, Jc]
        // Flush five (level 1) -> chips=160, mult=16
        // Played cards (5 jacks) -> 10 + 10 + 10 + 10 + 10 == 50 chips
        // (160 + 50) * 16 = 3360
        let cards = vec![jack, jack, jack, jack, jack];
        let hand = SelectHand::new(cards).best_hand().unwrap();
        let score = g.calc_score(hand);
        assert_eq!(score, 3360.0);
    }

    #[test]
    fn test_calc_score_traced_matches_calc_score() {
        // guards calc_score/calc_score_traced against silently diverging
        let ace = Card::new(Value::Ace, Suit::Heart);
        let king = Card::new(Value::King, Suit::Diamond);
        let jack = Card::new(Value::Jack, Suit::Club);

        let fixtures = vec![
            vec![ace, king, jack],
            vec![king, king, ace],
            vec![ace, ace, ace, king],
            vec![king, king, king, king, ace],
            vec![jack, jack, jack, jack, jack],
        ];

        for cards in fixtures {
            let hand = SelectHand::new(cards).best_hand().unwrap();

            let mut plain = Game::default();
            let plain_score = plain.calc_score(hand.clone());

            let mut traced = Game::default();
            let (traced_score, trace) = traced.calc_score_traced(hand);

            assert_eq!(plain_score, traced_score);
            assert!(!trace.0.is_empty());
        }
    }

    #[test]
    fn test_calc_score_traced_hand_and_played_card_steps() {
        let mut g = Game::default();
        let ace = Card::new(Value::Ace, Suit::Heart);
        let king = Card::new(Value::King, Suit::Diamond);
        let jack = Card::new(Value::Jack, Suit::Club);

        // Same fixture as test_calc_score's first case, best hand is the ace alone.
        let hand = SelectHand::new(vec![ace, king, jack]).best_hand().unwrap();
        let (score, trace) = g.calc_score_traced(hand);
        assert_eq!(score, 16.0);

        assert_eq!(trace.0.len(), 2);

        assert_eq!(
            trace.0[0].source,
            ScoreSource::HandLevel(HandRank::HighCard)
        );
        assert_eq!(trace.0[0].chips_before, 0.0);
        assert_eq!(trace.0[0].chips_after, 5.0);
        assert_eq!(trace.0[0].mult_before, 0.0);
        assert_eq!(trace.0[0].mult_after, 1.0);
        assert!(!trace.0[0].retrigger);

        assert_eq!(trace.0[1].source, ScoreSource::PlayedCard(ace));
        assert_eq!(trace.0[1].chips_before, 5.0);
        assert_eq!(trace.0[1].chips_after, 16.0);
        assert_eq!(trace.0[1].mult_before, 1.0);
        assert_eq!(trace.0[1].mult_after, 1.0);
        assert!(!trace.0[1].retrigger);
    }

    #[test]
    fn test_calc_score_traced_held_card_steps() {
        let mut g = Game::default();
        let ace = Card::new(Value::Ace, Suit::Heart);
        let mut steel_king = Card::new(Value::King, Suit::Diamond);
        steel_king.enhancement = Some(Enhancement::Steel);

        // Held, not played — g.available.extend() leaves cards unselected.
        g.available.extend(vec![steel_king]);

        // mult=2 baseline so Steel's `mult += mult/2` has a nonzero result.
        let hand = SelectHand::new(vec![ace, ace]).best_hand().unwrap();
        let (score, trace) = g.calc_score_traced(hand);

        let held_steps: Vec<_> = trace
            .0
            .iter()
            .filter(|s| matches!(s.source, ScoreSource::HeldCard(_)))
            .collect();
        assert_eq!(held_steps.len(), 1);
        assert_eq!(held_steps[0].source, ScoreSource::HeldCard(steel_king));
        assert_eq!(held_steps[0].mult_before, 2.0);
        assert_eq!(held_steps[0].mult_after, 3.0);
        assert_eq!(held_steps[0].chips_before, held_steps[0].chips_after);

        // Pair (level 1): 10 chips, 2 mult. Played (2 aces): +11+11 chips.
        // Held Steel king: mult 2 -> 3. (10 + 22) * 3 = 96.
        assert_eq!(score, 96.0);
    }

    #[test]
    fn test_handle_score() {
        let mut g = Game::default();
        g.start();
        g.stage = Stage::Blind(Blind::Small);
        g.blind = Some(Blind::Small);

        // Not enough to pass
        let required = g.required_score();
        let score = required - 1.0;

        let passed = g.handle_score(score).unwrap();
        assert!(!passed);
        assert_eq!(g.score, score);

        // Enough to pass now
        let passed = g.handle_score(1.0).unwrap();
        assert!(passed);
        assert_eq!(g.score, required);
        assert_eq!(g.stage, Stage::PostBlind());
    }

    #[test]
    fn test_clear_blind() {
        let mut g = Game::default();
        g.start();
        g.deal();
        g.clear_blind();
        // all cards return to deck, available is empty
        assert_eq!(g.deck.len(), 52);
        assert_eq!(g.available.cards().len(), 0);
    }

    #[test]
    fn test_hidden_cards_survive_sort_and_reveal_on_plain_draw() {
        let mut g = Game::default();
        g.start();
        g.stage = Stage::Blind(Blind::Small);
        g.blind = Some(Blind::Small);

        g.deal();
        let hidden: Vec<usize> = g.available.cards().iter().take(2).map(|c| c.id).collect();
        for id in &hidden {
            g.hide_card(*id);
        }
        // Flags are keyed by id, so sorting keeps them even as positions move.
        g.handle_action(Action::SortHand(crate::action::SortBy::Rank))
            .expect("sort in a blind");
        for id in &hidden {
            assert!(g.is_card_hidden(*id));
        }

        // Entering the hand without a boss that keeps cards down flips the
        // card face-up, so a face-down draw-pile flag does not carry over.
        g.available.empty();
        let next = g.deck.cards()[0];
        g.hide_card(next.id);
        g.draw(1);
        assert!(!g.is_card_hidden(next.id));
        assert!(g.available.cards().iter().any(|card| card.id == next.id));
    }

    #[test]
    fn test_hidden_jokers_survive_draw_and_sort() {
        let mut g = Game::default();
        g.start();
        g.stage = Stage::Blind(Blind::Small);
        g.blind = Some(Blind::Small);
        g.jokers.push(Jokers::TheJoker(TheJoker::default()));
        g.register_jokers();
        let id = g.jokers[0].instance_id();
        g.hide_joker(id);

        g.deal();
        g.draw(1);
        g.handle_action(Action::SortHand(crate::action::SortBy::Suit))
            .expect("sort in a blind");

        assert!(g.is_joker_hidden(id));
        assert_eq!(g.hidden_joker_ids().len(), 1);
        assert!(g.reveal_joker(id));
        assert!(!g.is_joker_hidden(id));
        assert!(!g.reveal_joker(id));
    }

    #[test]
    fn test_masked_for_planner_hides_identity_and_keeps_position() {
        let mut g = Game::default();
        g.stage = Stage::Blind(Blind::Small);
        g.blind = Some(Blind::Small);
        let mut ace = Card::new(Value::Ace, Suit::Heart);
        ace.enhancement = Some(Enhancement::Gold);
        ace.edition = Edition::Foil;
        let two = Card::new(Value::Two, Suit::Club);
        g.available.extend(vec![ace, two]);
        g.hide_card(ace.id);

        let masked = g.masked_for_planner();
        let masked_card = masked.available.cards()[0];
        assert_eq!(masked_card.id, ace.id);
        assert!(masked.is_card_hidden(ace.id));
        assert_eq!(masked_card.value, Value::Two);
        assert_eq!(masked_card.suit, Suit::Spade);
        assert_eq!(masked_card.enhancement, None);
        assert_eq!(masked_card.edition, Edition::Base);
        assert_eq!(masked_card.seal, None);
        // Visible cards and the original game are untouched.
        assert_eq!(masked.available.cards()[1], two);
        assert_eq!(g.available.cards()[0].value, Value::Ace);
    }

    #[test]
    fn test_clear_blind_clears_hidden_state() {
        let mut g = Game::default();
        g.start();
        let ace = Card::new(Value::Ace, Suit::Heart);
        g.available.extend(vec![ace]);
        g.hide_card(ace.id);
        g.jokers.push(Jokers::TheJoker(TheJoker::default()));
        g.register_jokers();
        let id = g.jokers[0].instance_id();
        g.hide_joker(id);

        g.clear_blind();
        assert!(!g.is_card_hidden(ace.id));
        assert!(!g.is_joker_hidden(id));
    }

    // --- Amber Acorn ---

    /// A fresh Boss-select state with three distinct Jokers and a fixed RNG.
    fn amber_acorn_game(seed: u64) -> Game {
        let mut g = Game::default();
        g.start();
        let ids = ["j_joker", "j_greedy_joker", "j_lusty_joker"];
        g.jokers = ids
            .iter()
            .enumerate()
            .map(|(index, id)| {
                let mut joker = Jokers::from_id(id).expect("known joker");
                joker.set_instance_id(index + 1);
                joker
            })
            .collect();
        g.register_jokers();
        g.current_boss = Some(BossBlind::AmberAcorn);
        g.blind = Some(Blind::Big);
        g.stage = Stage::PreBlind();
        g.reseed(seed);
        g
    }

    fn joker_order(game: &Game) -> Vec<usize> {
        game.jokers
            .iter()
            .map(|joker| joker.instance_id())
            .collect()
    }

    #[test]
    fn test_amber_acorn_hides_all_jokers_and_may_reorder() {
        let mut reordered = false;
        for seed in 0..64 {
            let mut g = amber_acorn_game(seed);
            let before = joker_order(&g);
            g.select_blind(Blind::Boss).expect("boss blind");

            // Every Joker is face down and the lineup is the same set.
            assert_eq!(g.hidden_joker_ids().len(), before.len());
            for id in &before {
                assert!(g.is_joker_hidden(*id), "seed {seed}: joker {id} visible");
            }
            let after = joker_order(&g);
            let mut sorted_before = before.clone();
            sorted_before.sort_unstable();
            let mut sorted_after = after.clone();
            sorted_after.sort_unstable();
            assert_eq!(sorted_after, sorted_before);
            reordered |= after != before;
        }
        assert!(
            reordered,
            "the backend shuffle should reorder at least one seeded lineup"
        );
    }

    #[test]
    fn test_amber_acorn_no_jokers_does_not_panic() {
        let mut g = Game::default();
        g.start();
        g.current_boss = Some(BossBlind::AmberAcorn);
        g.blind = Some(Blind::Big);
        g.stage = Stage::PreBlind();
        g.select_blind(Blind::Boss).expect("boss blind");

        assert!(g.jokers.is_empty());
        assert!(!g.has_hidden_jokers());
        assert!(g.hidden_joker_ids().is_empty());
    }

    #[test]
    fn test_other_bosses_do_not_hide_jokers() {
        let mut g = amber_acorn_game(1);
        g.current_boss = Some(BossBlind::Club);
        g.select_blind(Blind::Boss).expect("boss blind");

        assert!(!g.has_hidden_jokers());
        assert!(g.hidden_joker_ids().is_empty());
    }

    #[test]
    fn test_amber_acorn_reveal_keeps_the_shuffled_order() {
        // Blind clear.
        let mut cleared = amber_acorn_game(7);
        cleared.select_blind(Blind::Boss).expect("boss blind");
        assert!(cleared.has_hidden_jokers());
        let shuffled = joker_order(&cleared);
        cleared.clear_blind();
        assert!(!cleared.has_hidden_jokers());
        assert_eq!(joker_order(&cleared), shuffled);

        // Sale-disabled boss.
        let mut sold = amber_acorn_game(7);
        sold.select_blind(Blind::Boss).expect("boss blind");
        let shuffled = joker_order(&sold);
        sold.set_boss_disabled_by_sale(true);
        assert!(!sold.has_hidden_jokers());
        assert_eq!(joker_order(&sold), shuffled);

        // Luchador sold during the blind.
        let mut luchador = amber_acorn_game(7);
        luchador.select_blind(Blind::Boss).expect("boss blind");
        let shuffled = joker_order(&luchador);
        luchador
            .jokers
            .push(Jokers::Luchador(balatro_types::joker::Luchador::default()));
        luchador.register_jokers();
        let luchador_index = luchador.jokers.len() - 1;
        luchador.sell_joker(luchador_index).expect("sell luchador");
        assert!(!luchador.has_hidden_jokers());
        assert_eq!(joker_order(&luchador), shuffled);

        // Chicot acquired mid-blind disables the boss immediately.
        let mut chicot = amber_acorn_game(7);
        chicot.select_blind(Blind::Boss).expect("boss blind");
        let shuffled = joker_order(&chicot);
        chicot
            .jokers
            .push(Jokers::Chicot(balatro_types::joker::Chicot::default()));
        chicot.register_jokers();
        assert!(!chicot.has_hidden_jokers());
        assert_eq!(&joker_order(&chicot)[..shuffled.len()], &shuffled[..]);
    }

    // --- The Fish / The House / The Mark / The Wheel ---

    fn hidden_boss_game(boss: BossBlind, deck: Vec<Card>) -> Game {
        let mut g = Game {
            current_boss: Some(boss),
            blind: Some(Blind::Boss),
            stage: Stage::Blind(Blind::Boss),
            ..Default::default()
        };
        g.required_score_override = Some(1_000_000.0);
        g.plays = 4;
        g.discards_remaining = g.discards_per_round();
        g.deck = Deck::from_cards(deck);
        g.available.empty();
        g
    }

    fn flat_deck(n: usize, value: Value, suit: Suit) -> Vec<Card> {
        (0..n).map(|_| Card::new(value, suit)).collect()
    }

    #[test]
    fn test_fish_hides_only_replacement_draws_after_a_play() {
        let mut g = hidden_boss_game(BossBlind::Fish, flat_deck(20, Value::Two, Suit::Club));
        g.draw(g.hand_size());
        assert!(
            g.hidden_card_ids().is_empty(),
            "the opening deal is face-up"
        );

        // A discard before any played hand does not set `prepped`.
        let discarded = g.available.cards()[0];
        g.select_card(discarded).expect("select discards");
        let discard_draw = g.deck.cards()[0].id;
        g.discard_selected().expect("can discard");
        assert!(!g.is_card_hidden(discard_draw));
        assert!(g.hidden_card_ids().is_empty());

        // The first played hand turns `prepped` on, hiding replacements.
        let played = g.available.cards()[0];
        g.select_card(played).expect("select play");
        let replacement = g.deck.cards()[0].id;
        g.play_selected().expect("can play");
        assert!(g.is_card_hidden(replacement));
        assert_eq!(g.hidden_card_ids(), &HashSet::from([replacement]));

        // Playing the hidden card reveals it; the next replacement is hidden.
        let hidden_card = g
            .available
            .cards()
            .into_iter()
            .find(|card| card.id == replacement)
            .expect("hidden replacement is in hand");
        g.select_card(hidden_card).expect("select hidden card");
        let next_replacement = g.deck.cards()[0].id;
        g.play_selected().expect("can play hidden card");
        assert!(!g.is_card_hidden(replacement));
        assert!(g.is_card_hidden(next_replacement));
    }

    #[test]
    fn test_house_hides_the_opening_deal_until_first_action() {
        let mut g = hidden_boss_game(BossBlind::House, flat_deck(20, Value::Three, Suit::Diamond));
        g.draw(g.hand_size());
        assert!(
            g.available
                .cards()
                .iter()
                .all(|card| g.is_card_hidden(card.id)),
            "the opening deal is hidden"
        );

        // Hidden flags are keyed by id, so sorting keeps them.
        let hidden_before: HashSet<usize> = g.hidden_card_ids().clone();
        g.handle_action(Action::SortHand(crate::action::SortBy::Rank))
            .expect("sort in a blind");
        assert_eq!(g.hidden_card_ids(), &hidden_before);

        // A redeal with The House active hides the fresh hand too.
        g.deal();
        assert!(
            g.available
                .cards()
                .iter()
                .all(|card| g.is_card_hidden(card.id)),
            "the redealt hand is hidden"
        );

        // The first discard ends the opening; replacements draw face-up.
        let discarded = g.available.cards()[0];
        g.select_card(discarded).expect("select discards");
        let replacement = g.deck.cards()[0].id;
        g.discard_selected().expect("can discard");
        assert!(!g.is_card_hidden(discarded.id));
        assert!(!g.is_card_hidden(replacement));
        let hidden_in_hand = g
            .available
            .cards()
            .into_iter()
            .filter(|card| g.is_card_hidden(card.id))
            .count();
        assert_eq!(hidden_in_hand, 7);

        // Playing a still-hidden card reveals it; its replacement is face-up.
        let played = g.available.cards()[0];
        assert!(g.is_card_hidden(played.id));
        g.select_card(played).expect("select play");
        let after_play = g.deck.cards()[0].id;
        g.play_selected().expect("can play");
        assert!(!g.is_card_hidden(played.id));
        assert!(!g.is_card_hidden(after_play));

        g.clear_blind();
        assert!(g.hidden_card_ids().is_empty());
    }

    fn mark_deck() -> Vec<Card> {
        vec![
            Card::new(Value::Ace, Suit::Spade),
            Card::new(Value::King, Suit::Heart),
            Card::new(Value::Queen, Suit::Diamond),
            Card::new(Value::Jack, Suit::Club),
            Card::new(Value::Ten, Suit::Spade),
            Card::new(Value::Nine, Suit::Heart),
            Card::new(Value::Two, Suit::Diamond),
            Card::new(Value::Three, Suit::Club),
        ]
    }

    fn is_natural_face(card: &Card) -> bool {
        matches!(card.value, Value::Jack | Value::Queen | Value::King)
    }

    #[test]
    fn test_mark_hides_only_drawn_face_cards() {
        let mut g = hidden_boss_game(BossBlind::Mark, mark_deck());
        g.draw(8);
        for card in g.available.cards() {
            assert_eq!(
                g.is_card_hidden(card.id),
                is_natural_face(&card),
                "{:?} of {:?}",
                card.value,
                card.suit
            );
        }
    }

    #[test]
    fn test_mark_face_rules_follow_the_effect_registry() {
        // Smeared Joker changes suits only, so it must not change face-ness.
        let mut smeared = hidden_boss_game(BossBlind::Mark, mark_deck());
        smeared
            .jokers
            .push(Jokers::SmearedJoker(crate::joker::SmearedJoker::default()));
        smeared.register_jokers();
        smeared.draw(8);
        for card in smeared.available.cards() {
            assert_eq!(smeared.is_card_hidden(card.id), is_natural_face(&card));
        }

        // Pareidolia (`AllCardsAreFace`) matches `card:is_face(true)`.
        let mut pareidolia = hidden_boss_game(BossBlind::Mark, mark_deck());
        pareidolia
            .jokers
            .push(Jokers::Pareidolia(crate::joker::Pareidolia::default()));
        pareidolia.register_jokers();
        pareidolia.draw(8);
        assert_eq!(pareidolia.hidden_card_ids().len(), 8);
    }

    #[test]
    fn test_wheel_hides_draws_by_probability_roll() {
        // prob_mult 7 makes the 1/7 Wheel roll certain; 0 makes it impossible.
        let mut always =
            hidden_boss_game(BossBlind::Wheel, flat_deck(20, Value::Four, Suit::Heart));
        always.prob_mult = 7;
        always.draw(always.hand_size());
        assert_eq!(always.hidden_card_ids().len(), always.hand_size());

        let mut never = hidden_boss_game(BossBlind::Wheel, flat_deck(20, Value::Four, Suit::Heart));
        never.prob_mult = 0;
        never.draw(never.hand_size());
        assert!(never.hidden_card_ids().is_empty());
    }

    #[test]
    fn test_wheel_consumes_one_roll_per_drawn_card() {
        let mut g = hidden_boss_game(BossBlind::Wheel, flat_deck(8, Value::Five, Suit::Club));
        g.prob_mode = ProbMode::Scripted;
        g.prob_script = vec![true, false, false, false, false, false, false, true];
        g.prob_script_pos = 0;
        g.draw(8);

        let cards = g.available.cards();
        assert!(g.is_card_hidden(cards[0].id));
        for card in &cards[1..7] {
            assert!(!g.is_card_hidden(card.id));
        }
        assert!(g.is_card_hidden(cards[7].id));
    }

    #[test]
    fn test_disabled_boss_hides_nothing() {
        let mut g = hidden_boss_game(BossBlind::Wheel, flat_deck(8, Value::Six, Suit::Spade));
        g.prob_mult = 7;
        g.boss_disabled_by_sale = true;
        g.draw(8);
        assert!(g.hidden_card_ids().is_empty());
    }

    #[test]
    fn test_other_bosses_do_not_hide_hand_draws() {
        let mut g = hidden_boss_game(BossBlind::Goad, flat_deck(8, Value::Queen, Suit::Spade));
        g.prob_mult = 7;
        g.draw(8);
        assert!(g.hidden_card_ids().is_empty());
    }

    #[test]
    fn test_hook_discards_reveal_hidden_held_cards() {
        let ace = Card::new(Value::Ace, Suit::Heart);
        let held: Vec<Card> = [
            Value::Two,
            Value::Three,
            Value::Four,
            Value::Five,
            Value::Six,
        ]
        .into_iter()
        .map(|value| Card::new(value, Suit::Diamond))
        .collect();
        let mut g = hook_game(&[ace], &held);
        for card in &held {
            g.hide_card(card.id);
        }

        g.play_selected().expect("can play");
        let hooked: Vec<Card> = g
            .discarded
            .iter()
            .filter(|card| held.iter().any(|held| held.id == card.id))
            .copied()
            .collect();
        assert_eq!(hooked.len(), 2);
        for card in hooked {
            assert!(!g.is_card_hidden(card.id));
        }
    }

    #[test]
    fn test_cerulean_bell_deal_selects_exactly_one_forced_card() {
        let mut g = Game::default();
        g.stage = Stage::Blind(Blind::Boss);
        g.blind = Some(Blind::Boss);
        g.current_boss = Some(BossBlind::CeruleanBell);

        g.deal();

        let forced = g.forced_card_id.expect("a forced card is chosen on deal");
        assert_eq!(g.available.selected().len(), 1);
        assert_eq!(g.available.selected()[0].id, forced);
        assert!(g.available.cards().iter().any(|card| card.id == forced));
    }

    #[test]
    fn test_cerulean_bell_ignores_deselecting_the_forced_card() {
        let mut g = deal_into_cerulean_bell();
        let forced = g.forced_card_id.expect("forced card");
        let card = g
            .available
            .cards()
            .into_iter()
            .find(|c| c.id == forced)
            .unwrap();

        g.handle_action(Action::DeselectCard(card))
            .expect("deselect is ignored, not an error");

        assert_eq!(g.forced_card_id, Some(forced));
        assert!(g.available.selected().iter().any(|card| card.id == forced));
    }

    #[test]
    fn test_cerulean_bell_rejects_a_play_without_the_forced_card() {
        let mut g = deal_into_cerulean_bell();
        let cards = g.available.cards();
        let forced = g.forced_card_id.expect("forced card");
        let other = cards
            .iter()
            .find(|card| card.id != forced)
            .copied()
            .unwrap();

        g.available = Available::from_cards(
            cards
                .iter()
                .map(|card| (*card, card.id == other.id))
                .collect(),
        );
        let plays_before = g.plays;
        assert!(matches!(g.play_selected(), Err(GameError::InvalidAction)));
        assert_eq!(g.plays, plays_before, "rejected play must not spend a hand");

        g.set_forced_card_id(forced);
        g.select_card(other).expect("select the other card");
        g.play_selected().expect("play includes the forced card");
    }

    #[test]
    fn test_cerulean_bell_live_play_adds_an_omitted_forced_card() {
        let mut g = deal_into_cerulean_bell();
        let forced = g.forced_card_id.expect("forced card");
        let other = g
            .available
            .cards()
            .into_iter()
            .find(|card| card.id != forced)
            .unwrap();
        let hands_before = g.total_hands_played;

        g.apply_live_action(LiveAction::Play(vec![other.id]))
            .expect("live play includes the forced card automatically");

        assert_eq!(g.total_hands_played, hands_before + 1);
    }

    #[test]
    fn test_cerulean_bell_live_action_rejects_exceeding_the_selection_limit() {
        let mut g = deal_into_cerulean_bell();
        g.config.selected_max = 1;
        let forced = g.forced_card_id.expect("forced card");
        let other = g
            .available
            .cards()
            .into_iter()
            .find(|card| card.id != forced)
            .unwrap();

        assert!(matches!(
            g.apply_live_action(LiveAction::Play(vec![other.id])),
            Err(GameError::InvalidAction)
        ));
        assert_eq!(g.total_hands_played, 0);
    }

    #[test]
    fn test_cerulean_bell_draws_a_new_forced_card_after_play_and_discard() {
        let mut g = deal_into_cerulean_bell();
        let forced = g.forced_card_id.expect("forced card");
        let other = g
            .available
            .cards()
            .into_iter()
            .find(|card| card.id != forced)
            .unwrap();
        g.select_card(other).unwrap();
        g.play_selected().expect("play forced card plus another");

        let after_play = g.forced_card_id.expect("new forced card after play");
        assert_ne!(after_play, forced);
        assert!(g
            .available
            .selected()
            .iter()
            .any(|card| card.id == after_play));

        g.handle_action(Action::Discard())
            .expect("discard the new forced card");
        let after_discard = g.forced_card_id.expect("new forced card after discard");
        assert_ne!(after_discard, after_play);
        assert!(g
            .available
            .selected()
            .iter()
            .any(|card| card.id == after_discard));
    }

    #[test]
    fn test_cerulean_bell_disabled_by_luchador_does_not_force_a_card() {
        let mut g = Game::default();
        g.stage = Stage::Blind(Blind::Boss);
        g.blind = Some(Blind::Boss);
        g.current_boss = Some(BossBlind::CeruleanBell);
        g.boss_disabled_by_luchador = true;

        g.deal();

        assert_eq!(g.forced_card_id, None);
        assert!(g.available.selected().is_empty());
    }

    #[test]
    fn test_cerulean_bell_clears_on_clear_blind() {
        let mut g = deal_into_cerulean_bell();
        assert!(g.forced_card_id.is_some());

        g.clear_blind();

        assert_eq!(g.forced_card_id, None);
    }

    fn deal_into_cerulean_bell() -> Game {
        let mut game = Game::default();
        game.stage = Stage::Blind(Blind::Boss);
        game.blind = Some(Blind::Boss);
        game.current_boss = Some(BossBlind::CeruleanBell);
        game.deal();
        game
    }

    #[test]
    fn test_active_boss_during_boss_blind() {
        let g = Game {
            current_boss: Some(BossBlind::Club),
            blind: Some(Blind::Boss),
            ..Default::default()
        };
        assert_eq!(g.active_boss(), Some(BossBlind::Club));
    }

    #[test]
    fn test_active_boss_none_outside_boss_round() {
        let g = Game {
            current_boss: Some(BossBlind::Club),
            blind: Some(Blind::Small),
            ..Default::default()
        };
        assert_eq!(g.active_boss(), None);
    }

    #[test]
    fn test_active_boss_none_when_chicot_held() {
        use crate::joker::*;
        let g = Game {
            current_boss: Some(BossBlind::Club),
            blind: Some(Blind::Boss),
            jokers: vec![Jokers::Chicot(Chicot::default())],
            ..Default::default()
        };
        assert_eq!(g.active_boss(), None);
    }

    #[test]
    fn test_active_boss_none_when_luchador_disabled() {
        let g = Game {
            current_boss: Some(BossBlind::Club),
            blind: Some(Blind::Boss),
            boss_disabled_by_luchador: true,
            ..Default::default()
        };
        assert_eq!(g.active_boss(), None);
    }

    #[test]
    fn test_boss_disabled_by_luchador_resets_on_clear_blind() {
        let mut g = Game {
            boss_disabled_by_luchador: true,
            ..Default::default()
        };
        g.clear_blind();
        assert!(!g.boss_disabled_by_luchador);
    }

    #[test]
    fn test_played_this_ante_accumulates_and_resets() {
        let mut g = Game::default();
        g.start();
        g.stage = Stage::Blind(Blind::Small);
        g.blind = Some(Blind::Small);
        g.deal();

        let first = g.available.cards()[0];
        g.select_card(first).expect("select first");
        g.play_selected().expect("play first");
        let second = g.available.cards()[0];
        g.select_card(second).expect("select second");
        g.play_selected().expect("play second");

        assert_eq!(g.played_this_ante().len(), 2);
        assert!(g.played_this_ante().contains(&first.id));
        assert!(g.played_this_ante().contains(&second.id));

        // Same ante: clearing the blind keeps the set.
        g.clear_blind();
        assert_eq!(g.played_this_ante().len(), 2);

        // Ante transition: clearing the Boss blind starts a fresh set.
        g.ante_current = Ante::One;
        g.current_boss = Some(BossBlind::Wall);
        g.blind = Some(Blind::Boss);
        g.stage = Stage::Blind(Blind::Boss);
        g.score = g.required_score();
        g.handle_score(0.0).expect("boss cleared");
        assert_eq!(g.ante_current, Ante::Two);
        assert!(g.played_this_ante().is_empty());
    }

    #[test]
    fn test_boss_start_most_played_hand_snapshots_on_boss_select() {
        let mut g = Game::default();
        g.start();
        for _ in 0..5 {
            g.planetarium.play(HandRank::Flush);
        }

        g.select_blind(Blind::Small).expect("small blind");
        assert_eq!(g.boss_start_most_played_hand, None);

        g.blind = Some(Blind::Big);
        g.stage = Stage::PreBlind();
        g.select_blind(Blind::Boss).expect("boss blind");
        assert_eq!(g.boss_start_most_played_hand, Some(HandRank::Flush));

        g.clear_blind();
        assert_eq!(g.boss_start_most_played_hand, None);
    }

    #[test]
    fn test_forced_card_id_set_clear_and_serde() {
        let mut g = Game::default();
        assert_eq!(g.forced_card_id, None);
        g.set_forced_card_id(42);
        assert_eq!(g.forced_card_id, Some(42));

        let json = g.to_json().expect("serialize");
        let mut restored = Game::from_json(&json).expect("deserialize");
        assert_eq!(restored.forced_card_id, Some(42));

        restored.clear_forced_card_id();
        assert_eq!(restored.forced_card_id, None);
        restored.set_forced_card_id(7);
        restored.clear_blind();
        assert_eq!(restored.forced_card_id, None);
    }

    #[test]
    fn test_boss_disabled_by_sale_returns_none_and_resets() {
        let mut g = Game {
            current_boss: Some(BossBlind::Club),
            blind: Some(Blind::Boss),
            ..Default::default()
        };
        assert_eq!(g.active_boss(), Some(BossBlind::Club));

        g.set_boss_disabled_by_sale(true);
        assert!(g.boss_disabled_by_sale());
        assert_eq!(g.active_boss(), None);

        g.clear_blind();
        assert!(!g.boss_disabled_by_sale());
        assert_eq!(g.active_boss(), Some(BossBlind::Club));
    }

    #[test]
    fn test_water_zeroes_discards_at_blind_start_and_restores_on_clear() {
        let mut g = Game::default();
        g.start();
        let normal = g.discards_per_round();
        assert!(normal > 0);

        g.current_boss = Some(BossBlind::Water);
        g.blind = Some(Blind::Big);
        g.stage = Stage::PreBlind();
        g.select_blind(Blind::Boss).expect("boss blind");

        assert_eq!(g.discards_remaining, 0);
        assert_eq!(g.discards(), 0);

        g.clear_blind();
        assert_eq!(g.discards_remaining, g.discards_per_round());
    }

    #[test]
    fn test_club_boss_debuffs_club_cards() {
        // King alone: (5 + 10) * 1 = 15 baseline; debuffed, contributes 0 -> 5.
        let mut g = Game {
            current_boss: Some(BossBlind::Club),
            blind: Some(Blind::Boss),
            ..Default::default()
        };

        // doesn't debuff heart
        let king_h = Card::new(Value::King, Suit::Heart);
        let hand = SelectHand::new(vec![king_h]).best_hand().unwrap();
        assert_eq!(g.calc_score(hand), 15.0);

        // debuffs club
        let king_c = Card::new(Value::King, Suit::Club);
        let hand = SelectHand::new(vec![king_c]).best_hand().unwrap();
        assert_eq!(g.calc_score(hand), 5.0);
    }

    #[test]
    fn test_goad_boss_debuffs_spade_cards() {
        let mut g = Game {
            current_boss: Some(BossBlind::Goad),
            blind: Some(Blind::Boss),
            ..Default::default()
        };
        let king = Card::new(Value::King, Suit::Spade);
        let hand = SelectHand::new(vec![king]).best_hand().unwrap();
        assert_eq!(g.calc_score(hand), 5.0);
    }

    #[test]
    fn test_head_boss_debuffs_heart_cards() {
        let mut g = Game {
            current_boss: Some(BossBlind::Head),
            blind: Some(Blind::Boss),
            ..Default::default()
        };
        let king = Card::new(Value::King, Suit::Heart);
        let hand = SelectHand::new(vec![king]).best_hand().unwrap();
        assert_eq!(g.calc_score(hand), 5.0);
    }

    #[test]
    fn test_window_boss_debuffs_diamond_cards() {
        let mut g = Game {
            current_boss: Some(BossBlind::Window),
            blind: Some(Blind::Boss),
            ..Default::default()
        };
        let king = Card::new(Value::King, Suit::Diamond);
        let hand = SelectHand::new(vec![king]).best_hand().unwrap();
        assert_eq!(g.calc_score(hand), 5.0);
    }

    #[test]
    fn test_plant_boss_debuffs_face_cards() {
        let mut g = Game {
            current_boss: Some(BossBlind::Plant),
            blind: Some(Blind::Boss),
            ..Default::default()
        };
        let king = Card::new(Value::King, Suit::Heart);
        let king_hand = SelectHand::new(vec![king]).best_hand().unwrap();
        assert_eq!(g.calc_score(king_hand), 5.0);

        // Non-face card in the same round, unaffected by Plant.
        // (5 + 10) * 1 = 15.
        let ten = Card::new(Value::Ten, Suit::Heart);
        let ten_hand = SelectHand::new(vec![ten]).best_hand().unwrap();
        assert_eq!(g.calc_score(ten_hand), 15.0);
    }

    #[test]
    fn test_pillar_debuffs_cards_played_earlier_in_the_ante() {
        let mut g = Game {
            current_boss: Some(BossBlind::Pillar),
            blind: Some(Blind::Boss),
            stage: Stage::Blind(Blind::Boss),
            ..Default::default()
        };
        g.plays = 4;
        let ace = Card::new(Value::Ace, Suit::Heart);
        g.available = Available::from_cards(vec![(ace, false)]);
        g.apply_live_action(LiveAction::Play(vec![ace.id]))
            .expect("play");
        assert!(g.is_card_debuffed(&ace));
    }

    #[test]
    fn test_tooth_boss_charges_one_dollar_per_played_card() {
        let cards = card_list(&[
            (Value::Ace, Suit::Heart),
            (Value::King, Suit::Spade),
            (Value::Queen, Suit::Club),
        ]);
        let hand = SelectHand::new(cards.clone()).best_hand().unwrap();
        let mut g = Game {
            current_boss: Some(BossBlind::Tooth),
            blind: Some(Blind::Boss),
            stage: Stage::Blind(Blind::Boss),
            money: 10,
            ..Default::default()
        };
        // High Card: (5 + 11) * 1 = 16; the charge does not affect score.
        assert_eq!(g.calc_score(hand.clone()), 16.0);
        assert_eq!(g.money, 7);
        assert_eq!(g.debt, 0);
        assert!(g.boss_triggered_this_hand);

        // Negative dollars are represented as debt, matching the client's
        // negative G.GAME.dollars.
        g.money = 1;
        g.debt = 0;
        assert_eq!(g.calc_score(hand), 16.0);
        assert_eq!(g.money, 0);
        assert_eq!(g.debt, 2);
    }

    #[test]
    fn test_tooth_pure_money_delta_counts_the_full_charge() {
        let cards = card_list(&[
            (Value::Ace, Suit::Heart),
            (Value::King, Suit::Spade),
            (Value::Queen, Suit::Club),
        ]);
        let mut g = Game {
            current_boss: Some(BossBlind::Tooth),
            blind: Some(Blind::Boss),
            stage: Stage::Blind(Blind::Boss),
            money: 10,
            ..Default::default()
        };
        let evaluation = g.calc_score_pure(&cards).expect("legal play");
        assert_eq!(evaluation.money_delta, -3.0);

        g.money = 1;
        let evaluation = g.calc_score_pure(&cards).expect("legal play");
        assert_eq!(evaluation.money_delta, -3.0);
    }

    #[test]
    fn test_ox_boss_zeroes_money_for_most_played_hand() {
        let ace = Card::new(Value::Ace, Suit::Heart);
        let hand = SelectHand::new(vec![ace]).best_hand().unwrap();
        let mut g = Game {
            current_boss: Some(BossBlind::Ox),
            blind: Some(Blind::Boss),
            stage: Stage::Blind(Blind::Boss),
            boss_start_most_played_hand: Some(HandRank::HighCard),
            money: 10,
            ..Default::default()
        };
        assert_eq!(g.calc_score(hand), 16.0);
        assert_eq!(g.money, 0);
        assert_eq!(g.debt, 0);
        assert!(g.boss_triggered_this_hand);
    }

    #[test]
    fn test_ox_boss_ignores_non_matching_hand() {
        let ace = Card::new(Value::Ace, Suit::Heart);
        let hand = SelectHand::new(vec![ace]).best_hand().unwrap();
        let mut g = Game {
            current_boss: Some(BossBlind::Ox),
            blind: Some(Blind::Boss),
            stage: Stage::Blind(Blind::Boss),
            boss_start_most_played_hand: Some(HandRank::Flush),
            money: 10,
            ..Default::default()
        };
        assert_eq!(g.calc_score(hand), 16.0);
        assert_eq!(g.money, 10);
        assert!(!g.boss_triggered_this_hand);
    }

    #[test]
    fn test_ox_boss_zeroes_money_before_bull_scores() {
        let ace = Card::new(Value::Ace, Suit::Heart);
        let hand = SelectHand::new(vec![ace]).best_hand().unwrap();
        let make = |most_played| {
            let mut g = Game {
                current_boss: Some(BossBlind::Ox),
                blind: Some(Blind::Boss),
                stage: Stage::Blind(Blind::Boss),
                boss_start_most_played_hand: Some(most_played),
                money: 10,
                jokers: vec![Jokers::Bull(Bull::default())],
                ..Default::default()
            };
            g.register_jokers();
            g
        };

        // Bull would add $10 * 2 = 20 chips if it still saw the money.
        assert_eq!(make(HandRank::Flush).calc_score(hand.clone()), 36.0);
        assert_eq!(make(HandRank::HighCard).calc_score(hand), 16.0);
    }

    #[test]
    fn test_ox_pure_money_delta_reflects_zeroing() {
        let ace = Card::new(Value::Ace, Suit::Heart);
        let mut g = Game {
            current_boss: Some(BossBlind::Ox),
            blind: Some(Blind::Boss),
            stage: Stage::Blind(Blind::Boss),
            boss_start_most_played_hand: Some(HandRank::HighCard),
            money: 10,
            ..Default::default()
        };
        let evaluation = g.calc_score_pure(&[ace]).expect("legal play");
        assert_eq!(evaluation.money_delta, -10.0);

        g.boss_start_most_played_hand = Some(HandRank::Flush);
        let evaluation = g.calc_score_pure(&[ace]).expect("legal play");
        assert_eq!(evaluation.money_delta, 0.0);
    }

    #[test]
    fn test_pillar_debuffs_cards_played_in_earlier_blinds_of_the_ante() {
        use balatro_types::joker::Luchador;

        let mut g = Game::default();
        g.start();

        // Small blind: play one tracked card.
        g.stage = Stage::Blind(Blind::Small);
        g.blind = Some(Blind::Small);
        let earlier = Card::new(Value::Two, Suit::Club);
        g.available = Available::from_cards(vec![(earlier, false)]);
        g.apply_live_action(LiveAction::Play(vec![earlier.id]))
            .expect("small blind play");
        g.clear_blind();

        // Big blind: play a second tracked card.
        g.stage = Stage::Blind(Blind::Big);
        g.blind = Some(Blind::Big);
        let big = Card::new(Value::Three, Suit::Diamond);
        g.available = Available::from_cards(vec![(big, false)]);
        g.apply_live_action(LiveAction::Play(vec![big.id]))
            .expect("big blind play");
        g.clear_blind();

        // Boss blind: earlier cards are debuffed, the fresh hand is not.
        g.stage = Stage::Blind(Blind::Boss);
        g.blind = Some(Blind::Boss);
        g.current_boss = Some(BossBlind::Pillar);
        g.plays = g.plays_per_round();
        let fresh = Card::new(Value::Ace, Suit::Heart);
        assert!(g.is_card_debuffed(&earlier));
        assert!(g.is_card_debuffed(&big));
        assert!(!g.is_card_debuffed(&fresh));

        // A boss-start play scores normally: (5 + 11) * 1 = 16.
        let hand = SelectHand::new(vec![fresh]).best_hand().unwrap();
        assert_eq!(g.calc_score(hand), 16.0);

        // Luchador disables the boss and clears the inherited debuffs.
        g.jokers.push(Jokers::Luchador(Luchador::default()));
        g.register_jokers();
        g.sell_joker(0).expect("sell luchador");
        assert!(g.boss_disabled_by_luchador());
        assert!(!g.is_card_debuffed(&earlier));
        assert!(!g.is_card_debuffed(&big));

        // Crossing into the next ante drops the played-this-ante set.
        g.stage = Stage::Blind(Blind::Boss);
        g.blind = Some(Blind::Boss);
        g.current_boss = Some(BossBlind::Wall);
        g.score = g.required_score();
        g.handle_score(0.0).expect("boss cleared");
        assert!(g.played_this_ante().is_empty());
    }

    #[test]
    fn test_verdant_leaf_debuffs_every_playing_card_not_jokers() {
        let mut g = Game {
            current_boss: Some(BossBlind::VerdantLeaf),
            blind: Some(Blind::Boss),
            stage: Stage::Blind(Blind::Boss),
            ..Default::default()
        };
        let ace = Card::new(Value::Ace, Suit::Heart);
        let king = Card::new(Value::King, Suit::Spade);
        assert!(g.is_card_debuffed(&ace));
        assert!(g.is_card_debuffed(&king));

        // Debuffed cards contribute no chips, but Joker scoring still applies:
        // base High Card 5 chips * (1 + 4) mult = 25.
        g.jokers.push(Jokers::TheJoker(TheJoker::default()));
        g.register_jokers();
        let hand = SelectHand::new(vec![ace]).best_hand().unwrap();
        assert_eq!(g.calc_score(hand), 25.0);
    }

    #[test]
    fn test_selling_a_joker_disables_verdant_leaf_and_clears_debuffs() {
        let mut g = Game {
            current_boss: Some(BossBlind::VerdantLeaf),
            blind: Some(Blind::Boss),
            stage: Stage::Blind(Blind::Boss),
            ..Default::default()
        };
        let ace = Card::new(Value::Ace, Suit::Heart);
        g.debuffed_cards.insert(ace.id);
        g.jokers.push(Jokers::TheJoker(TheJoker::default()));
        g.register_jokers();
        g.sell_joker(0).expect("sell joker");

        assert!(g.boss_disabled_by_sale());
        assert_eq!(g.active_boss(), None);
        assert!(!g.is_card_debuffed(&ace));

        // The next play scores normally: (5 + 11) * 1 = 16.
        let hand = SelectHand::new(vec![ace]).best_hand().unwrap();
        assert_eq!(g.calc_score(hand), 16.0);
    }

    #[test]
    fn test_selling_a_joker_leaves_other_boss_debuffs_alone() {
        let mut g = Game {
            current_boss: Some(BossBlind::Club),
            blind: Some(Blind::Boss),
            stage: Stage::Blind(Blind::Boss),
            ..Default::default()
        };
        let two = Card::new(Value::Two, Suit::Club);
        g.debuffed_cards.insert(two.id);
        g.jokers.push(Jokers::TheJoker(TheJoker::default()));
        g.register_jokers();
        g.sell_joker(0).expect("sell joker");

        assert!(!g.boss_disabled_by_sale());
        assert_eq!(g.active_boss(), Some(BossBlind::Club));
        assert!(g.debuffed_cards.contains(&two.id));
    }

    #[test]
    fn test_verdant_leaf_held_gold_does_not_pay_until_joker_sold() {
        let mut g = Game {
            current_boss: Some(BossBlind::VerdantLeaf),
            blind: Some(Blind::Boss),
            stage: Stage::Blind(Blind::Boss),
            ..Default::default()
        };
        let mut gold = Card::new(Value::Two, Suit::Heart);
        gold.enhancement = Some(Enhancement::Gold);
        g.available = Available::from_cards(vec![(gold, false)]);

        g.handle_round_end();
        assert_eq!(g.money, 0);

        g.jokers.push(Jokers::TheJoker(TheJoker::default()));
        g.register_jokers();
        g.sell_joker(0).expect("sell joker");
        // Ignore the sale proceeds; only the held payout matters here.
        g.money = 0;
        g.handle_round_end();
        assert_eq!(g.money, 3);
    }

    #[test]
    fn test_verdant_leaf_held_blue_seal_needs_joker_sale_for_planet() {
        let mut g = Game {
            current_boss: Some(BossBlind::VerdantLeaf),
            blind: Some(Blind::Boss),
            stage: Stage::Blind(Blind::Boss),
            ..Default::default()
        };
        let mut card = Card::new(Value::Two, Suit::Heart);
        card.seal = Some(Seal::Blue);
        g.available = Available::from_cards(vec![(card, false)]);

        g.handle_round_end();
        assert!(g.consumables.is_empty());

        g.jokers.push(Jokers::TheJoker(TheJoker::default()));
        g.register_jokers();
        g.sell_joker(0).expect("sell joker");
        g.handle_round_end();
        assert_eq!(g.consumables.len(), 1);
        assert!(matches!(g.consumables[0], Consumable::Planet(_)));
    }

    #[test]
    fn test_wild_card_debuffed_by_suit_boss_despite_different_suit() {
        let mut g = Game {
            current_boss: Some(BossBlind::Window),
            blind: Some(Blind::Boss),
            ..Default::default()
        };
        // Wild matches every suit, so it's debuffed by the
        // Diamond-debuffing Window boss despite its literal suit (Heart).
        let mut wild_ace = Card::new(Value::Ace, Suit::Heart);
        wild_ace.enhancement = Some(Enhancement::Wild);
        let wild_hand = SelectHand::new(vec![wild_ace]).best_hand().unwrap();
        assert_eq!(g.calc_score(wild_hand), 5.0);

        // Control: a genuinely Heart (non-Wild) card isn't debuffed by Window.
        // (5 + 11) * 1 = 16.
        let plain_ace = Card::new(Value::Ace, Suit::Heart);
        let plain_hand = SelectHand::new(vec![plain_ace]).best_hand().unwrap();
        assert_eq!(g.calc_score(plain_hand), 16.0);
    }

    #[test]
    fn test_stone_kicker_not_debuffed_by_suit_boss() {
        // Stone cards have no suit, so The Club cannot debuff them; the
        // kicker still scores +50. (5 + 11) + 50 = 66.
        let mut g = Game {
            current_boss: Some(BossBlind::Club),
            blind: Some(Blind::Boss),
            ..Default::default()
        };
        let ace = Card::new(Value::Ace, Suit::Heart);
        let mut stone = Card::new(Value::Two, Suit::Club);
        stone.enhancement = Some(Enhancement::Stone);
        let hand = SelectHand::new(vec![ace, stone]).best_hand().unwrap();
        assert_eq!(g.calc_score(hand), 66.0);
    }

    #[test]
    fn test_debuff_only_applies_during_boss_round() {
        // Same Club King as test_club_boss_debuffs_club_cards, but blind is
        // Small, not Boss - active_boss() returns None (Step 2's
        // round-scoping gate), so the debuff never applies.
        let mut g = Game {
            current_boss: Some(BossBlind::Club),
            blind: Some(Blind::Small),
            ..Default::default()
        };
        let king = Card::new(Value::King, Suit::Club);
        let hand = SelectHand::new(vec![king]).best_hand().unwrap();
        assert_eq!(g.calc_score(hand), 15.0);
    }

    #[test]
    fn test_debuffed_card_still_counts_for_hand_type() {
        // Two Club Kings still form a Pair even though both are debuffed -
        // hand-type detection happens upstream of calc_score_inner. Pair
        // level 1: chips=10, mult=2; neither King contributes chips ->
        // 10 * 2 = 20.
        let mut g = Game {
            current_boss: Some(BossBlind::Club),
            blind: Some(Blind::Boss),
            ..Default::default()
        };
        let king1 = Card::new(Value::King, Suit::Club);
        let king2 = Card::new(Value::King, Suit::Club);
        let hand = SelectHand::new(vec![king1, king2]).best_hand().unwrap();
        assert_eq!(hand.rank, HandRank::OnePair);
        assert_eq!(g.calc_score(hand), 20.0);
    }

    #[test]
    fn test_debuffed_card_loses_seal_money() {
        let mut g = Game {
            current_boss: Some(BossBlind::Club),
            blind: Some(Blind::Boss),
            ..Default::default()
        };
        let money_before = g.money;
        let mut king = Card::new(Value::King, Suit::Club);
        king.seal = Some(Seal::Gold);
        let hand = SelectHand::new(vec![king]).best_hand().unwrap();
        g.calc_score(hand);
        assert_eq!(g.money, money_before);
    }

    #[test]
    fn test_debuffed_held_card_loses_enhancement() {
        let mut g = Game {
            current_boss: Some(BossBlind::Club),
            blind: Some(Blind::Boss),
            ..Default::default()
        };
        let money_before = g.money;
        let ace = Card::new(Value::Ace, Suit::Heart);
        let mut gold_king = Card::new(Value::King, Suit::Club);
        gold_king.enhancement = Some(Enhancement::Gold);
        g.available.extend(vec![gold_king]);
        let hand = SelectHand::new(vec![ace]).best_hand().unwrap();
        g.calc_score(hand);
        assert_eq!(g.money, money_before);
    }

    #[test]
    fn test_debuffed_card_skips_retrigger() {
        // Red Seal normally doubles trigger_count_played; under the Club
        // boss, the debuffed card's contribution (and its retrigger) are
        // skipped entirely - score matches the bare base level, not a
        // doubled-then-zeroed contribution.
        let mut g = Game {
            current_boss: Some(BossBlind::Club),
            blind: Some(Blind::Boss),
            ..Default::default()
        };
        let mut king = Card::new(Value::King, Suit::Club);
        king.seal = Some(Seal::Red);
        let hand = SelectHand::new(vec![king]).best_hand().unwrap();
        assert_eq!(g.calc_score(hand), 5.0);
    }

    #[test]
    fn test_non_debuffed_filters_out_debuffed_cards() {
        let g = Game {
            current_boss: Some(BossBlind::Club),
            blind: Some(Blind::Boss),
            ..Default::default()
        };
        let club_king = Card::new(Value::King, Suit::Club);
        let heart_ace = Card::new(Value::Ace, Suit::Heart);
        let cards = [club_king, heart_ace];
        assert_eq!(g.non_debuffed(cards.iter()), vec![heart_ace]);
    }

    #[test]
    fn test_boss_triggered_this_hand_set_on_debuff() {
        let mut g = Game {
            current_boss: Some(BossBlind::Club),
            blind: Some(Blind::Boss),
            ..Default::default()
        };
        let king = Card::new(Value::King, Suit::Club);
        let hand = SelectHand::new(vec![king]).best_hand().unwrap();
        g.calc_score(hand);
        assert!(g.boss_triggered_this_hand);
    }

    #[test]
    fn test_boss_triggered_this_hand_false_without_debuff() {
        let mut g = Game {
            current_boss: Some(BossBlind::Club),
            blind: Some(Blind::Boss),
            ..Default::default()
        };
        let ace = Card::new(Value::Ace, Suit::Heart);
        let hand = SelectHand::new(vec![ace]).best_hand().unwrap();
        g.calc_score(hand);
        assert!(!g.boss_triggered_this_hand);
    }

    #[test]
    fn test_boss_triggered_this_hand_resets_each_hand() {
        let mut g = Game {
            current_boss: Some(BossBlind::Club),
            blind: Some(Blind::Boss),
            ..Default::default()
        };
        let king = Card::new(Value::King, Suit::Club);
        let hand = SelectHand::new(vec![king]).best_hand().unwrap();
        g.calc_score(hand);
        assert!(g.boss_triggered_this_hand);

        let ace = Card::new(Value::Ace, Suit::Heart);
        let hand2 = SelectHand::new(vec![ace]).best_hand().unwrap();
        g.calc_score(hand2);
        assert!(!g.boss_triggered_this_hand);
    }

    #[test]
    fn test_boss_triggered_this_hand_false_for_debuffed_held_card_without_enhancement() {
        // A bare (no enhancement) debuffed held card was never going to
        // contribute anything in the held-card loop - the debuff didn't
        // actually block anything, so it shouldn't pay Matador.
        let mut g = Game {
            current_boss: Some(BossBlind::Club),
            blind: Some(Blind::Boss),
            ..Default::default()
        };
        let held_king = Card::new(Value::King, Suit::Club);
        g.available.extend(vec![held_king]);
        let ace = Card::new(Value::Ace, Suit::Heart);
        let hand = SelectHand::new(vec![ace]).best_hand().unwrap();
        g.calc_score(hand);
        assert!(!g.boss_triggered_this_hand);
    }

    #[test]
    fn test_boss_triggered_this_hand_true_for_debuffed_held_gold_card() {
        let mut g = Game {
            current_boss: Some(BossBlind::Club),
            blind: Some(Blind::Boss),
            ..Default::default()
        };
        let mut held_king = Card::new(Value::King, Suit::Club);
        held_king.enhancement = Some(Enhancement::Gold);
        g.available.extend(vec![held_king]);
        let ace = Card::new(Value::Ace, Suit::Heart);
        let hand = SelectHand::new(vec![ace]).best_hand().unwrap();
        g.calc_score(hand);
        assert!(g.boss_triggered_this_hand);
    }

    // --- Group B: required-score multiplier (Wall, VioletVessel, Needle) ---

    #[test]
    fn test_wall_boss_quadruples_required_score() {
        let g = Game {
            current_boss: Some(BossBlind::Wall),
            blind: Some(Blind::Boss),
            ..Default::default()
        };
        assert_eq!(g.required_score(), 300.0 * 4.0);
    }

    #[test]
    fn test_violet_vessel_boss_sextuples_required_score() {
        let g = Game {
            current_boss: Some(BossBlind::VioletVessel),
            blind: Some(Blind::Boss),
            ..Default::default()
        };
        assert_eq!(g.required_score(), 300.0 * 6.0);
    }

    #[test]
    fn test_needle_boss_reduces_required_score() {
        let g = Game {
            current_boss: Some(BossBlind::Needle),
            blind: Some(Blind::Boss),
            ..Default::default()
        };
        assert_eq!(g.required_score(), 300.0);
    }

    #[test]
    fn test_needle_boss_starts_with_one_play_and_restores_on_clear() {
        let mut g = Game::default();
        g.start();
        let normal = g.plays_per_round();
        assert!(normal > 1);

        g.current_boss = Some(BossBlind::Needle);
        g.blind = Some(Blind::Big);
        g.stage = Stage::PreBlind();
        g.select_blind(Blind::Boss).expect("boss blind");

        assert_eq!(g.plays, 1);
        // The round modifier is local to the blind, not a global change.
        assert_eq!(g.plays_per_round(), normal);

        g.clear_blind();
        assert_eq!(g.plays, normal);
    }

    #[test]
    fn test_needle_boss_disabled_keeps_normal_plays() {
        let mut g = Game::default();
        g.start();
        let normal = g.plays_per_round();

        g.current_boss = Some(BossBlind::Needle);
        g.blind = Some(Blind::Big);
        g.stage = Stage::PreBlind();
        g.boss_disabled_by_luchador = true;
        g.select_blind(Blind::Boss).expect("boss blind");

        assert_eq!(g.active_boss(), None);
        assert_eq!(g.plays, normal);
    }

    #[test]
    fn test_required_score_default_boss_multiplier_for_other_bosses() {
        let g = Game {
            current_boss: Some(BossBlind::Club),
            blind: Some(Blind::Boss),
            ..Default::default()
        };
        assert_eq!(g.required_score(), 300.0 * 2.0);
    }

    #[test]
    fn test_required_score_returns_to_default_when_boss_disabled() {
        let g = Game {
            current_boss: Some(BossBlind::Wall),
            blind: Some(Blind::Boss),
            boss_disabled_by_luchador: true,
            ..Default::default()
        };
        assert_eq!(g.required_score(), 300.0 * 2.0);
    }

    #[test]
    fn test_boss_required_score_previews_before_boss_blind_selected() {
        let g = Game {
            current_boss: Some(BossBlind::Wall),
            blind: Some(Blind::Big),
            stage: Stage::PreBlind(),
            ..Default::default()
        };
        // required_score() reflects the *current* blind (Big), not Boss -
        // boss_required_score() previews the upcoming Boss's number instead.
        assert_eq!(g.required_score(), 300.0 * 1.5);
        assert_eq!(g.boss_required_score(), 300.0 * 4.0);
    }

    // --- Group C: hand-level chip/mult halving (Flint) ---

    #[test]
    fn test_flint_boss_rounds_pair_base_chips_and_mult() {
        let mut g = Game {
            current_boss: Some(BossBlind::Flint),
            blind: Some(Blind::Boss),
            ..Default::default()
        };
        let king1 = Card::new(Value::King, Suit::Heart);
        let king2 = Card::new(Value::King, Suit::Diamond);
        let hand = SelectHand::new(vec![king1, king2]).best_hand().unwrap();
        // OnePair level 1: (10, 2) -> floor(10/2 + 0.5)=5, floor(2/2 + 0.5)=1.
        // Cards unaffected: +20 chips. (5 + 20) * 1 = 25.
        assert_eq!(g.calc_score(hand), 25.0);
    }

    #[test]
    fn test_flint_boss_level_one_high_card_rounds_up() {
        let mut g = Game {
            current_boss: Some(BossBlind::Flint),
            blind: Some(Blind::Boss),
            ..Default::default()
        };
        let ace = Card::new(Value::Ace, Suit::Heart);
        let hand = SelectHand::new(vec![ace]).best_hand().unwrap();
        // HighCard level 1: (5, 1) -> client formula yields (3, 1), not (2, 0).
        // Ace contributes 11 chips: (3 + 11) * 1 = 14.
        assert_eq!(g.calc_score(hand), 14.0);
    }

    #[test]
    fn test_flint_boss_mult_rounds_up() {
        let mut g = Game {
            current_boss: Some(BossBlind::Flint),
            blind: Some(Blind::Boss),
            ..Default::default()
        };
        let hand = card_list(&[
            (Value::King, Suit::Heart),
            (Value::King, Suit::Diamond),
            (Value::King, Suit::Club),
        ]);
        let hand = SelectHand::new(hand).best_hand().unwrap();
        // ThreeOfAKind level 1: (30, 3) -> (15, 2) (mult 1.5 rounds up).
        // Cards add 30 chips: (15 + 30) * 2 = 90.
        assert_eq!(g.calc_score(hand), 90.0);
    }

    #[test]
    fn test_flint_boss_sets_boss_triggered_this_hand() {
        let mut g = Game {
            current_boss: Some(BossBlind::Flint),
            blind: Some(Blind::Boss),
            ..Default::default()
        };
        let ace = Card::new(Value::Ace, Suit::Heart);
        let hand = SelectHand::new(vec![ace]).best_hand().unwrap();
        g.calc_score(hand);
        assert!(g.boss_triggered_this_hand);
    }

    // --- The Psychic: fewer than five played cards debuff the whole hand ---

    #[test]
    fn test_psychic_boss_zeroes_base_for_four_card_play() {
        let mut g = Game {
            current_boss: Some(BossBlind::Psychic),
            blind: Some(Blind::Boss),
            ..Default::default()
        };
        let hand = SelectHand::new(vec![
            Card::new(Value::King, Suit::Heart),
            Card::new(Value::Two, Suit::Club),
            Card::new(Value::Seven, Suit::Spade),
            Card::new(Value::Nine, Suit::Diamond),
        ])
        .best_hand()
        .unwrap();
        assert_eq!(g.calc_score(hand), 0.0);
        assert!(g.boss_triggered_this_hand);
    }

    #[test]
    fn test_psychic_boss_allows_five_card_play() {
        let mut g = Game {
            current_boss: Some(BossBlind::Psychic),
            blind: Some(Blind::Boss),
            ..Default::default()
        };
        let hand = SelectHand::new(vec![
            Card::new(Value::King, Suit::Heart),
            Card::new(Value::Two, Suit::Club),
            Card::new(Value::Seven, Suit::Spade),
            Card::new(Value::Nine, Suit::Diamond),
            Card::new(Value::Four, Suit::Club),
        ])
        .best_hand()
        .unwrap();
        assert!(g.calc_score(hand) > 0.0);
    }

    #[test]
    fn test_psychic_boss_debuffs_card_enhancements_and_editions() {
        let mut g = Game {
            current_boss: Some(BossBlind::Psychic),
            blind: Some(Blind::Boss),
            ..Default::default()
        };
        let mut king = Card::new(Value::King, Suit::Diamond);
        king.enhancement = Some(Enhancement::Mult);
        let hand = SelectHand::new(vec![
            king,
            Card::new(Value::Two, Suit::Club),
            Card::new(Value::Seven, Suit::Spade),
            Card::new(Value::Nine, Suit::Heart),
        ])
        .best_hand()
        .unwrap();
        // The whole hand is debuffed: the Mult King contributes nothing.
        assert_eq!(g.calc_score(hand), 0.0);
        assert!(g.boss_triggered_this_hand);
    }

    #[test]
    fn test_psychic_boss_four_card_play_counts_hand_type() {
        let mut g = Game {
            current_boss: Some(BossBlind::Psychic),
            blind: Some(Blind::Boss),
            ..Default::default()
        };
        let hand = SelectHand::new(vec![
            Card::new(Value::King, Suit::Heart),
            Card::new(Value::Two, Suit::Club),
            Card::new(Value::Seven, Suit::Spade),
            Card::new(Value::Nine, Suit::Diamond),
        ])
        .best_hand()
        .unwrap();
        g.calc_score(hand);
        assert!(g.hand_ranks_played_this_round.contains(&HandRank::HighCard));
    }

    #[test]
    fn test_pure_scorer_agrees_with_calc_score_for_flint_needle_psychic() {
        let flint_cards = vec![Card::new(Value::Ace, Suit::Heart)];
        let psychic_four = card_list(&[
            (Value::King, Suit::Heart),
            (Value::Two, Suit::Club),
            (Value::Seven, Suit::Spade),
            (Value::Nine, Suit::Diamond),
        ]);
        let psychic_five = card_list(&[
            (Value::King, Suit::Heart),
            (Value::Two, Suit::Club),
            (Value::Seven, Suit::Spade),
            (Value::Nine, Suit::Diamond),
            (Value::Four, Suit::Club),
        ]);
        let needle_cards = card_list(&[
            (Value::King, Suit::Heart),
            (Value::Two, Suit::Club),
            (Value::Seven, Suit::Spade),
            (Value::Nine, Suit::Diamond),
            (Value::Four, Suit::Club),
        ]);

        for (boss, cards) in [
            (BossBlind::Flint, flint_cards),
            (BossBlind::Psychic, psychic_four),
            (BossBlind::Psychic, psychic_five),
            (BossBlind::Needle, needle_cards),
        ] {
            let mut g = Game {
                current_boss: Some(boss),
                blind: Some(Blind::Boss),
                available: Available::from_cards(cards.iter().map(|card| (*card, false)).collect()),
                ..Default::default()
            };
            let made = SelectHand::new(cards.clone()).best_hand().unwrap();
            let pure = g.calc_score_pure(&cards).expect("legal play").score;
            let exact = g.calc_score(made);
            assert_eq!(pure, exact, "pure scorer disagreed for {boss:?}");
        }
    }

    // --- The Mouth: only the first hand type may be played ---

    fn card_list(cards: &[(Value, Suit)]) -> Vec<Card> {
        cards
            .iter()
            .map(|(value, suit)| Card::new(*value, *suit))
            .collect()
    }

    fn mouth_game() -> Game {
        let mut g = Game {
            blind: Some(Blind::Boss),
            current_boss: Some(BossBlind::Mouth),
            stage: Stage::Blind(Blind::Boss),
            ..Default::default()
        };
        g.required_score_override = Some(1_000_000.0);
        g.plays = 4;
        g
    }

    fn set_hand(g: &mut Game, cards: &[Card]) {
        g.available = Available::from_cards(cards.iter().map(|card| (*card, true)).collect());
        g.deck = Deck::from_cards((0..10).map(|_| Card::new(Value::Two, Suit::Club)).collect());
    }

    #[test]
    fn test_mouth_locks_first_hand_type_and_allows_repeats() {
        let mut g = mouth_game();
        let pair = card_list(&[
            (Value::King, Suit::Heart),
            (Value::King, Suit::Diamond),
            (Value::Nine, Suit::Club),
            (Value::Seven, Suit::Spade),
            (Value::Four, Suit::Heart),
        ]);
        set_hand(&mut g, &pair);
        let before = g.score;
        g.play_selected().expect("first hand");
        assert!(g.score > before);
        assert_eq!(g.mouth_only_hand, Some(HandRank::OnePair));
        assert!(!g.boss_triggered_this_hand);

        // The same type is allowed and scores again.
        let pair2 = card_list(&[
            (Value::Ace, Suit::Club),
            (Value::Ace, Suit::Spade),
            (Value::Eight, Suit::Club),
            (Value::Six, Suit::Diamond),
            (Value::Three, Suit::Heart),
        ]);
        set_hand(&mut g, &pair2);
        let before = g.score;
        g.play_selected().expect("repeat hand");
        assert!(g.score > before);
        assert_eq!(g.mouth_only_hand, Some(HandRank::OnePair));
    }

    #[test]
    fn test_mouth_zeroes_a_different_hand_type() {
        let mut g = mouth_game();
        g.mouth_only_hand = Some(HandRank::OnePair);
        let full_house = card_list(&[
            (Value::Ace, Suit::Heart),
            (Value::Ace, Suit::Diamond),
            (Value::Ace, Suit::Club),
            (Value::Two, Suit::Spade),
            (Value::Two, Suit::Heart),
        ]);
        set_hand(&mut g, &full_house);
        let before = g.score;
        g.play_selected().expect("debuffed hand");
        assert_eq!(g.score, before);
        assert!(g.boss_triggered_this_hand);
        assert_eq!(g.hands_played_this_round, 1);
        assert!(g
            .hand_ranks_played_this_round
            .contains(&HandRank::FullHouse));
    }

    #[test]
    fn test_mouth_pure_evaluation_zeroes_disallowed_types() {
        let mut g = mouth_game();
        g.mouth_only_hand = Some(HandRank::OnePair);
        let full_house = card_list(&[
            (Value::Ace, Suit::Heart),
            (Value::Ace, Suit::Diamond),
            (Value::Ace, Suit::Club),
            (Value::Two, Suit::Spade),
            (Value::Two, Suit::Heart),
        ]);
        g.available = Available::from_cards(full_house.iter().map(|card| (*card, false)).collect());
        let evaluation = g.calc_score_pure(&full_house).expect("legal play");
        assert_eq!(evaluation.score, 0.0);
        assert_eq!(evaluation.min_score, 0.0);
        assert_eq!(evaluation.max_score, 0.0);
    }

    #[test]
    fn test_mouth_debuff_pays_matador() {
        let mut g = mouth_game();
        g.mouth_only_hand = Some(HandRank::OnePair);
        let mut matador = crate::joker::Jokers::Matador(crate::joker::Matador::default());
        matador.set_instance_id(1);
        g.jokers.push(matador);
        g.register_jokers();
        let full_house = card_list(&[
            (Value::Ace, Suit::Heart),
            (Value::Ace, Suit::Diamond),
            (Value::Ace, Suit::Club),
            (Value::Two, Suit::Spade),
            (Value::Two, Suit::Heart),
        ]);
        g.available = Available::from_cards(full_house.iter().map(|card| (*card, false)).collect());
        let hand = SelectHand::new(full_house).best_hand().unwrap();
        let money_before = g.money;
        assert_eq!(g.calc_score(hand), 0.0);
        assert_eq!(g.money, money_before + 8);
        assert!(g.boss_triggered_this_hand);
    }

    // --- The Eye: no repeated hand types in a round ---

    fn eye_game() -> Game {
        let mut g = Game {
            blind: Some(Blind::Boss),
            current_boss: Some(BossBlind::Eye),
            stage: Stage::Blind(Blind::Boss),
            ..Default::default()
        };
        g.required_score_override = Some(1_000_000.0);
        g.plays = 4;
        g
    }

    #[test]
    fn test_eye_zeroes_repeated_hand_types() {
        let mut g = eye_game();
        let two_pair = card_list(&[
            (Value::King, Suit::Heart),
            (Value::King, Suit::Diamond),
            (Value::Nine, Suit::Club),
            (Value::Nine, Suit::Spade),
            (Value::Four, Suit::Heart),
        ]);
        set_hand(&mut g, &two_pair);
        let before = g.score;
        g.play_selected().expect("first two pair");
        assert!(g.score > before);
        assert!(g.hand_ranks_played_this_round.contains(&HandRank::TwoPair));

        let repeated = card_list(&[
            (Value::Ace, Suit::Heart),
            (Value::Ace, Suit::Diamond),
            (Value::Eight, Suit::Club),
            (Value::Eight, Suit::Spade),
            (Value::Three, Suit::Heart),
        ]);
        set_hand(&mut g, &repeated);
        let before = g.score;
        g.play_selected().expect("repeated two pair");
        assert_eq!(g.score, before);
        assert!(g.boss_triggered_this_hand);

        // A different type is still allowed.
        let full_house = card_list(&[
            (Value::Queen, Suit::Heart),
            (Value::Queen, Suit::Diamond),
            (Value::Queen, Suit::Club),
            (Value::Seven, Suit::Spade),
            (Value::Seven, Suit::Heart),
        ]);
        set_hand(&mut g, &full_house);
        let before = g.score;
        g.play_selected().expect("full house");
        assert!(g.score > before);
        assert!(g
            .hand_ranks_played_this_round
            .contains(&HandRank::FullHouse));
    }

    #[test]
    fn test_eye_uses_its_own_hands_set_when_present() {
        let mut g = eye_game();
        g.hand_ranks_played_this_round.insert(HandRank::TwoPair);
        g.set_eye_hands(Some([HandRank::OnePair].into_iter().collect()));
        assert!(g.hand_debuffs(HandRank::OnePair));
        assert!(!g.hand_debuffs(HandRank::TwoPair));
    }

    #[test]
    fn test_eye_pure_evaluation_zeroes_a_repeated_type() {
        let mut g = eye_game();
        g.hand_ranks_played_this_round.insert(HandRank::TwoPair);
        let repeated = card_list(&[
            (Value::Ace, Suit::Heart),
            (Value::Ace, Suit::Diamond),
            (Value::Eight, Suit::Club),
            (Value::Eight, Suit::Spade),
            (Value::Three, Suit::Heart),
        ]);
        g.available = Available::from_cards(repeated.iter().map(|card| (*card, false)).collect());
        let evaluation = g.calc_score_pure(&repeated).expect("legal play");
        assert_eq!(evaluation.score, 0.0);
        assert_eq!(evaluation.min_score, 0.0);
        assert_eq!(evaluation.max_score, 0.0);
    }

    // --- Group D: delevel by one (Arm) ---

    #[test]
    fn test_arm_boss_decrements_level_by_one_not_to_one() {
        let mut g = Game {
            current_boss: Some(BossBlind::Arm),
            blind: Some(Blind::Boss),
            ..Default::default()
        };
        g.planetarium.level_up(HandRank::OnePair);
        g.planetarium.level_up(HandRank::OnePair);
        // level 3: (40, 4) -> Arm decrements once to level 2: (25, 3).
        let king1 = Card::new(Value::King, Suit::Heart);
        let king2 = Card::new(Value::King, Suit::Diamond);
        let hand = SelectHand::new(vec![king1, king2]).best_hand().unwrap();
        // (25 + 20) * 3 = 135, NOT level-1 (10 + 20) * 2 = 60.
        assert_eq!(g.calc_score(hand), 135.0);
    }

    #[test]
    fn test_arm_boss_decrement_is_permanent() {
        let mut g = Game {
            current_boss: Some(BossBlind::Arm),
            blind: Some(Blind::Boss),
            ..Default::default()
        };
        g.planetarium.level_up(HandRank::OnePair);
        g.planetarium.level_up(HandRank::OnePair);
        let king1 = Card::new(Value::King, Suit::Heart);
        let king2 = Card::new(Value::King, Suit::Diamond);
        let hand = SelectHand::new(vec![king1, king2]).best_hand().unwrap();
        g.calc_score(hand);
        assert_eq!(g.planetarium.level(HandRank::OnePair).level, 2);
    }

    #[test]
    fn test_arm_boss_cannot_decrement_below_level_one() {
        let mut g = Game {
            current_boss: Some(BossBlind::Arm),
            blind: Some(Blind::Boss),
            ..Default::default()
        };
        let king1 = Card::new(Value::King, Suit::Heart);
        let king2 = Card::new(Value::King, Suit::Diamond);
        let hand = SelectHand::new(vec![king1, king2]).best_hand().unwrap();
        // Already level 1: (10 + 20) * 2 = 60, unaffected.
        assert_eq!(g.calc_score(hand), 60.0);
        assert_eq!(g.planetarium.level(HandRank::OnePair).level, 1);
    }

    #[test]
    fn test_arm_boss_decrements_again_each_subsequent_play_until_level_one() {
        let mut g = Game {
            current_boss: Some(BossBlind::Arm),
            blind: Some(Blind::Boss),
            ..Default::default()
        };
        g.planetarium.level_up(HandRank::OnePair);
        g.planetarium.level_up(HandRank::OnePair);
        let hand = || {
            let king1 = Card::new(Value::King, Suit::Heart);
            let king2 = Card::new(Value::King, Suit::Diamond);
            SelectHand::new(vec![king1, king2]).best_hand().unwrap()
        };

        g.calc_score(hand()); // level 3 -> 2
        assert!(g.boss_triggered_this_hand);
        assert_eq!(g.planetarium.level(HandRank::OnePair).level, 2);

        g.calc_score(hand()); // level 2 -> 1
        assert!(g.boss_triggered_this_hand);
        assert_eq!(g.planetarium.level(HandRank::OnePair).level, 1);

        g.calc_score(hand()); // already level 1, no further decrement
        assert!(!g.boss_triggered_this_hand);
        assert_eq!(g.planetarium.level(HandRank::OnePair).level, 1);
    }

    #[test]
    fn test_arm_boss_triggers_matador_only_when_actually_deleveled() {
        let mut g = Game {
            current_boss: Some(BossBlind::Arm),
            blind: Some(Blind::Boss),
            ..Default::default()
        };
        let king1 = Card::new(Value::King, Suit::Heart);
        let king2 = Card::new(Value::King, Suit::Diamond);
        let hand = SelectHand::new(vec![king1, king2]).best_hand().unwrap();
        g.calc_score(hand);
        assert!(!g.boss_triggered_this_hand);
    }

    #[test]
    fn test_arm_boss_still_increments_real_play_count() {
        let mut g = Game {
            current_boss: Some(BossBlind::Arm),
            blind: Some(Blind::Boss),
            ..Default::default()
        };
        g.planetarium.level_up(HandRank::OnePair);
        let king1 = Card::new(Value::King, Suit::Heart);
        let king2 = Card::new(Value::King, Suit::Diamond);
        let hand = SelectHand::new(vec![king1, king2]).best_hand().unwrap();
        g.calc_score(hand);
        assert_eq!(g.planetarium.level(HandRank::OnePair).plays, 1);
    }

    // --- Group E, part 1: Water, Manacle, Serpent ---

    #[test]
    fn test_water_boss_blocks_discards() {
        let g = Game {
            current_boss: Some(BossBlind::Water),
            blind: Some(Blind::Boss),
            discards_remaining: 4,
            ..Default::default()
        };
        assert_eq!(g.discards(), 0);
        assert_eq!(g.discards_remaining, 4);
    }

    #[test]
    fn test_water_boss_discards_restored_when_disabled_mid_round() {
        let g = Game {
            current_boss: Some(BossBlind::Water),
            blind: Some(Blind::Boss),
            discards_remaining: 4,
            boss_disabled_by_luchador: true,
            ..Default::default()
        };
        assert_eq!(g.discards(), 4);
    }

    #[test]
    fn test_water_boss_no_effect_outside_boss_round() {
        let g = Game {
            current_boss: Some(BossBlind::Water),
            blind: Some(Blind::Small),
            discards_remaining: 4,
            ..Default::default()
        };
        assert_eq!(g.discards(), 4);
    }

    #[test]
    fn test_discard_selected_rejected_under_water() {
        let mut g = Game {
            current_boss: Some(BossBlind::Water),
            blind: Some(Blind::Big),
            stage: Stage::PreBlind(),
            ..Default::default()
        };
        g.select_blind(Blind::Boss).expect("can select boss blind");
        let card = g.available.cards()[0];
        g.select_card(card).expect("can select card");
        let before = g.discards_remaining;
        let result = g.discard_selected();
        assert!(matches!(result, Err(GameError::NoRemainingDiscards)));
        assert_eq!(g.discards_remaining, before);
    }

    #[test]
    fn test_manacle_boss_reduces_hand_size() {
        let g = Game {
            current_boss: Some(BossBlind::Manacle),
            blind: Some(Blind::Boss),
            ..Default::default()
        };
        assert_eq!(g.hand_size(), 7);
    }

    #[test]
    fn test_manacle_boss_deals_reduced_hand() {
        let mut g = Game {
            current_boss: Some(BossBlind::Manacle),
            blind: Some(Blind::Big),
            stage: Stage::PreBlind(),
            ..Default::default()
        };
        g.select_blind(Blind::Boss).expect("can select boss blind");
        assert_eq!(g.available.cards().len(), 7);
    }

    #[test]
    fn test_manacle_boss_no_effect_outside_boss_round() {
        let g = Game {
            current_boss: Some(BossBlind::Manacle),
            blind: Some(Blind::Small),
            ..Default::default()
        };
        assert_eq!(g.hand_size(), 8);
    }

    #[test]
    fn test_serpent_boss_grows_hand_when_fewer_than_three_removed() {
        let mut g = Game {
            current_boss: Some(BossBlind::Serpent),
            blind: Some(Blind::Big),
            stage: Stage::PreBlind(),
            ..Default::default()
        };
        g.select_blind(Blind::Boss).expect("can select boss blind");
        let cards: Vec<Card> = g.available.cards().into_iter().take(2).collect();
        for card in cards {
            g.select_card(card).expect("can select card");
        }
        g.discard_selected().expect("can discard");
        assert_eq!(g.available.cards().len(), 9);
    }

    #[test]
    fn test_serpent_boss_shrinks_hand_when_more_than_three_removed() {
        let mut g = Game {
            current_boss: Some(BossBlind::Serpent),
            blind: Some(Blind::Big),
            stage: Stage::PreBlind(),
            ..Default::default()
        };
        g.select_blind(Blind::Boss).expect("can select boss blind");
        let cards: Vec<Card> = g.available.cards().into_iter().take(5).collect();
        for card in cards {
            g.select_card(card).expect("can select card");
        }
        g.discard_selected().expect("can discard");
        assert_eq!(g.available.cards().len(), 6);
    }

    #[test]
    fn test_serpent_boss_applies_to_play_selected_too() {
        let mut g = Game {
            current_boss: Some(BossBlind::Serpent),
            blind: Some(Blind::Big),
            stage: Stage::PreBlind(),
            ..Default::default()
        };
        g.select_blind(Blind::Boss).expect("can select boss blind");
        let card = g.available.cards()[0];
        g.select_card(card).expect("can select card");
        g.play_selected().expect("can play selected");
        assert_eq!(g.available.cards().len(), 10);
    }

    #[test]
    fn test_serpent_boss_no_effect_outside_boss_round() {
        let mut g = Game {
            current_boss: Some(BossBlind::Serpent),
            blind: None,
            stage: Stage::PreBlind(),
            ..Default::default()
        };
        g.select_blind(Blind::Small)
            .expect("can select small blind");
        let cards: Vec<Card> = g.available.cards().into_iter().take(2).collect();
        for card in cards {
            g.select_card(card).expect("can select card");
        }
        g.discard_selected().expect("can discard");
        assert_eq!(g.available.cards().len(), 8);
    }

    // --- The Hook ---

    fn hook_game(played: &[Card], held: &[Card]) -> Game {
        let mut g = Game {
            current_boss: Some(BossBlind::Hook),
            blind: Some(Blind::Boss),
            stage: Stage::Blind(Blind::Boss),
            ..Default::default()
        };
        g.required_score_override = Some(1_000_000.0);
        g.plays = 4;
        g.discards_remaining = 4;
        g.config.available = played.len() + held.len();
        g.deck = Deck::from_cards((0..20).map(|_| Card::new(Value::Two, Suit::Club)).collect());
        g.available = Available::from_cards(
            played
                .iter()
                .map(|card| (*card, true))
                .chain(held.iter().map(|card| (*card, false)))
                .collect(),
        );
        g
    }

    #[test]
    fn test_hook_discards_held_cards_without_spending_a_discard() {
        let ace = Card::new(Value::Ace, Suit::Heart);
        let held: Vec<Card> = [
            Value::Two,
            Value::Three,
            Value::Four,
            Value::Five,
            Value::Six,
        ]
        .into_iter()
        .map(|value| Card::new(value, Suit::Diamond))
        .collect();
        let held_ids: Vec<usize> = held.iter().map(|card| card.id).collect();
        let mut g = hook_game(&[ace], &held);
        let before_discards = g.discards_remaining;

        g.play_selected().expect("can play");
        assert_eq!(g.score, 16.0, "the played Ace still scores normally");
        assert_eq!(g.discards_remaining, before_discards);
        assert_eq!(g.plays, 3);

        // Exactly two held cards were discarded and replaced.
        assert_eq!(g.total_cards_discarded, 2);
        let hook_discarded: Vec<usize> = g
            .discarded
            .iter()
            .map(|card| card.id)
            .filter(|id| held_ids.contains(id))
            .collect();
        assert_eq!(hook_discarded.len(), 2);
        assert!(hook_discarded.iter().all(|id| !g
            .available
            .cards()
            .iter()
            .any(|card| card.id == *id)));
        assert_eq!(g.available.cards().len(), 6);
    }

    #[test]
    fn test_hook_leaves_the_hand_short_until_after_scoring() {
        let ace = Card::new(Value::Ace, Suit::Heart);
        let held: Vec<Card> = [
            Value::Two,
            Value::Three,
            Value::Four,
            Value::Five,
            Value::Six,
        ]
        .into_iter()
        .map(|value| Card::new(value, Suit::Diamond))
        .collect();
        let mut g = hook_game(&[ace], &held);
        let hand = SelectHand::new(vec![ace]).best_hand().unwrap();
        let before = g.available.cards().len();

        g.calc_score(hand);

        assert_eq!(g.available.cards().len(), before - 2);
        assert_eq!(g.total_cards_discarded, 2);
    }

    #[test]
    fn test_hook_discard_fires_purple_seal() {
        let ace = Card::new(Value::Ace, Suit::Heart);
        let mut sealed = Card::new(Value::Two, Suit::Club);
        sealed.seal = Some(Seal::Purple);
        let mut g = hook_game(&[ace], &[sealed]);
        let hand = SelectHand::new(vec![ace]).best_hand().unwrap();

        assert_eq!(g.calc_score(hand), 16.0);
        assert_eq!(g.consumables.len(), 1);
        assert!(matches!(g.consumables[0], Consumable::Tarot(_)));
    }

    #[test]
    fn test_hook_discard_does_not_trigger_faceless_joker() {
        // Faceless pays only for 3+ face cards discarded at once, and The Hook
        // discards at most two, so the client never pays here either.
        let ace = Card::new(Value::Ace, Suit::Heart);
        let king = Card::new(Value::King, Suit::Club);
        let queen = Card::new(Value::Queen, Suit::Diamond);
        let mut g = hook_game(&[ace], &[king, queen]);
        g.jokers.push(crate::joker::Jokers::FacelessJoker(
            crate::joker::FacelessJoker::default(),
        ));
        g.register_jokers();
        let hand = SelectHand::new(vec![ace]).best_hand().unwrap();
        let money_before = g.money;

        g.calc_score(hand);
        assert_eq!(g.total_cards_discarded, 2);
        assert_eq!(g.money, money_before);
    }

    #[test]
    fn test_hook_discards_the_only_held_card() {
        let ace = Card::new(Value::Ace, Suit::Heart);
        let held = Card::new(Value::Two, Suit::Club);
        let mut g = hook_game(&[ace], &[held]);
        let hand = SelectHand::new(vec![ace]).best_hand().unwrap();

        g.calc_score(hand);
        assert_eq!(g.total_cards_discarded, 1);
        assert!(!g.available.cards().iter().any(|card| card.id == held.id));
    }

    #[test]
    fn test_hook_calc_score_pure_is_deterministic() {
        let ace = Card::new(Value::Ace, Suit::Heart);
        let held: Vec<Card> = [
            Value::Two,
            Value::Three,
            Value::Four,
            Value::Five,
            Value::Six,
        ]
        .into_iter()
        .map(|value| Card::new(value, Suit::Spade))
        .collect();
        let g = hook_game(&[ace], &held);

        let first = g.calc_score_pure(&[ace]).expect("legal play");
        let second = g.calc_score_pure(&[ace]).expect("legal play");
        assert_eq!(first.score, second.score);
        assert_eq!(first.score, 16.0);
    }

    #[test]
    fn test_discard_selected_spends_exactly_one_discard() {
        let mut g = Game::default();
        g.start();
        g.stage = Stage::Blind(Blind::Small);
        g.blind = Some(Blind::Small);
        g.deal();
        let before = g.discards_remaining;
        let card = g.available.cards()[0];
        g.select_card(card).expect("can select card");

        g.discard_selected().expect("can discard");
        assert_eq!(g.discards_remaining, before - 1);
        assert_eq!(g.available.cards().len(), g.config.available);
    }

    #[test]
    fn test_play_selected() {
        let mut g = Game::default();
        g.start();
        g.stage = Stage::Blind(Blind::Small);
        g.blind = Some(Blind::Small);
        g.deal();
        for card in g.available.cards().iter().take(5) {
            g.available.select_card(*card).expect("can select card");
        }

        assert_eq!(g.available.selected().len(), 5);
        // Artifically set score so blind passes
        g.score += g.required_score();
        g.play_selected().expect("can play selected");

        // Should have cleared blind
        assert_eq!(g.stage, Stage::PostBlind());
        // Score should reset to 0
        assert_eq!(g.score, g.config.base_score);
        // Plays and discards should reset
        assert_eq!(g.plays, g.config.plays);
        assert_eq!(g.discards_remaining, g.config.discards);
        // All cards back in deck after clear_blind, available is empty
        assert_eq!(g.deck.len(), 52);
        // Discarded should be length 0
        assert_eq!(g.discarded.len(), 0);
        // Available is empty until next blind starts
        assert_eq!(g.available.cards().len(), 0);
    }

    #[test]
    fn test_buy_joker() {
        let mut g = Game::default();
        g.start();
        g.stage = Stage::Shop();
        g.money = 10;
        let j1 = crate::joker::jokers_by_rarity(crate::joker::Rarity::Common)[0].clone();
        g.shop.jokers = vec![j1.clone().into()];
        g.buy_joker(j1.clone()).expect("buy joker");
        assert_eq!(g.money, 10 - j1.cost());
        assert_eq!(g.jokers.len(), 1);
    }

    #[test]
    fn test_buy_joker_uses_the_offer_cost_and_free_flag() {
        use crate::shop::JokerOffer;

        let mut g = Game::default();
        g.start();
        g.stage = Stage::Shop();
        g.money = 10;
        let j1 = crate::joker::jokers_by_rarity(crate::joker::Rarity::Common)[0].clone();
        let j2 = crate::joker::jokers_by_rarity(crate::joker::Rarity::Common)[1].clone();
        g.shop.jokers = vec![
            JokerOffer::with_cost(j1.clone(), 2, false),
            JokerOffer::with_cost(j2.clone(), 99, true),
        ];

        // A free offer costs nothing even though its listed price is absurd.
        g.buy_joker(j2).expect("buy free joker");
        assert_eq!(g.money, 10);
        // A non-free offer uses its own price, not the joker's base cost.
        g.buy_joker(j1).expect("buy costed joker");
        assert_eq!(g.money, 8);
    }

    #[test]
    fn test_buy_joker_discounts_the_offer_cost_not_the_item_cost() {
        use crate::shop::JokerOffer;

        let mut g = Game::default();
        g.start();
        g.stage = Stage::Shop();
        g.money = 100;
        g.vouchers = Vouchers::from_owned(vec![Voucher::ClearanceSale]);
        let joker = crate::joker::jokers_by_rarity(crate::joker::Rarity::Common)[0].clone();
        g.shop.jokers = vec![JokerOffer::with_cost(joker.clone(), 10, false)];

        g.buy_joker(joker).expect("buy joker");
        // 25% off the offer's $10, not 25% off the joker's base cost.
        assert_eq!(g.money, 93);
    }

    #[test]
    fn test_enhancement_bonus() {
        // High card Ace with Bonus: (5 + 11 + 30) * 1 = 46
        let mut g = Game::default();
        let mut ace = Card::new(Value::Ace, Suit::Heart);
        ace.enhancement = Some(Enhancement::Bonus);
        let hand = SelectHand::new(vec![ace]).best_hand().unwrap();
        assert_eq!(g.calc_score(hand), 46.0);
    }

    #[test]
    fn test_enhancement_mult() {
        // High card Ace with Mult: (5 + 11) * (1 + 4) = 80
        let mut g = Game::default();
        let mut ace = Card::new(Value::Ace, Suit::Heart);
        ace.enhancement = Some(Enhancement::Mult);
        let hand = SelectHand::new(vec![ace]).best_hand().unwrap();
        assert_eq!(g.calc_score(hand), 80.0);
    }

    #[test]
    fn test_enhancement_glass() {
        // High card Ace with Glass: (5 + 11) * (1 * 2) = 32
        let mut g = Game::default();
        let mut ace = Card::new(Value::Ace, Suit::Heart);
        ace.enhancement = Some(Enhancement::Glass);
        let hand = SelectHand::new(vec![ace]).best_hand().unwrap();
        assert_eq!(g.calc_score(hand), 32.0);
    }

    #[test]
    fn test_enhancement_stone_as_kicker() {
        // [Ace, Stone] -> High Card Ace; Stone kicker always scores +50
        // (5 + 11 + 50) * 1 = 66
        let mut g = Game::default();
        let ace = Card::new(Value::Ace, Suit::Heart);
        let mut stone = Card::new(Value::Two, Suit::Diamond);
        stone.enhancement = Some(Enhancement::Stone);
        let hand = SelectHand::new(vec![ace, stone]).best_hand().unwrap();
        assert_eq!(g.calc_score(hand), 66.0);
    }

    #[test]
    fn test_enhancement_steel_held() {
        // Pair of Kings scored; Steel King held (not played)
        // Pair level 1: chips=10, mult=2; both Kings score: chips=10+10+10=30
        // Steel held: mult = floor(2 * 1.5) = 3 -> score = 30 * 3 = 90
        let mut g = Game::default();
        let king1 = Card::new(Value::King, Suit::Heart);
        let king2 = Card::new(Value::King, Suit::Diamond);
        let mut steel_king = Card::new(Value::King, Suit::Spade);
        steel_king.enhancement = Some(Enhancement::Steel);
        g.available.extend(vec![steel_king]);
        let hand = SelectHand::new(vec![king1, king2]).best_hand().unwrap();
        assert_eq!(g.calc_score(hand), 90.0);
    }

    #[test]
    fn test_enhancement_gold_held() {
        // Gold is paid at the end of the round, not per hand scored.
        let mut g = Game::default();
        let mut gold_card = Card::new(Value::Two, Suit::Heart);
        gold_card.enhancement = Some(Enhancement::Gold);
        g.available.extend(vec![gold_card]);
        let ace = Card::new(Value::Ace, Suit::Spade);
        let hand = SelectHand::new(vec![ace]).best_hand().unwrap();
        g.calc_score(hand);
        assert_eq!(g.money, 0);
    }

    #[test]
    fn test_gold_held_pays_at_round_end() {
        let mut g = Game::default();
        let mut gold_card = Card::new(Value::Two, Suit::Heart);
        gold_card.enhancement = Some(Enhancement::Gold);
        g.available.extend(vec![gold_card]);
        g.handle_round_end();
        assert_eq!(g.money, 3);
    }

    #[test]
    fn test_gold_held_red_seal_pays_twice_at_round_end() {
        let mut g = Game::default();
        let mut gold_card = Card::new(Value::Two, Suit::Heart);
        gold_card.enhancement = Some(Enhancement::Gold);
        gold_card.seal = Some(Seal::Red);
        g.available.extend(vec![gold_card]);
        g.handle_round_end();
        assert_eq!(g.money, 6);
    }

    #[test]
    fn test_stone_only_scores_high_card_plus_stone_chips() {
        let mut stone = Card::new(Value::Ten, Suit::Heart);
        stone.enhancement = Some(Enhancement::Stone);
        let mut g = Game::default();
        let hand = SelectHand::new(vec![stone]).best_hand().unwrap();
        // High Card base 5 chips and the Stone kicker's +50 chips.
        assert_eq!(g.calc_score(hand), 55.0);
    }

    #[test]
    fn test_stone_kicker_applies_edition_and_gold_seal() {
        let ace = Card::new(Value::Ace, Suit::Heart);
        let mut stone = Card::new(Value::Two, Suit::Diamond);
        stone.enhancement = Some(Enhancement::Stone);
        stone.edition = Edition::Polychrome;
        stone.seal = Some(Seal::Gold);
        let hand = SelectHand::new(vec![ace, stone]).best_hand().unwrap();

        let mut g = Game::default();
        // (5 + 11 + 50) chips * 1.5 = 99; Gold seal pays $3.
        assert_eq!(g.calc_score(hand), 99.0);
        assert_eq!(g.money, 3);
    }

    #[test]
    fn test_calc_score_pure_consumes_a_hand_for_final_hand_effects() {
        let card = Card::new(Value::Ace, Suit::Heart);
        let mut game = Game::default();
        game.plays = 1;
        game.jokers = vec![Jokers::Dusk(crate::joker::Dusk::default())];
        game.effect_registry
            .register_jokers(game.jokers.clone(), &game.clone());
        game.available = Available::from_cards(vec![(card, false)]);

        let evaluation = game.calc_score_pure(&[card]).expect("legal play");
        // Dusk retriggers the final hand: (5 + 11 + 11) * 1 = 27.
        assert_eq!(evaluation.score, 27.0);

        // With another hand left, Dusk does not fire: (5 + 11) * 1 = 16.
        let mut not_final = game.clone();
        not_final.plays = 2;
        let evaluation = not_final.calc_score_pure(&[card]).expect("legal play");
        assert_eq!(evaluation.score, 16.0);
    }

    #[test]
    fn test_midas_mask_overwrites_bonus_before_scoring() {
        let mut g = Game::default();
        g.jokers = vec![Jokers::MidasMask(crate::joker::MidasMask::default())];
        g.effect_registry
            .register_jokers(g.jokers.clone(), &g.clone());

        let mut cards = Vec::new();
        for suit in [Suit::Heart, Suit::Diamond, Suit::Club] {
            let mut card = Card::new(Value::King, suit);
            card.enhancement = Some(Enhancement::Bonus);
            cards.push(card);
        }
        let hand = SelectHand::new(cards).best_hand().unwrap();

        // Midas turns the scored Kings Gold before scoring, so the +30 Bonus
        // is overwritten. Trips: 30 base + 30 card chips = 60 chips, 3 mult.
        assert_eq!(g.calc_score(hand), 180.0);
    }

    #[test]
    fn test_splash_scores_all_played_kickers() {
        use crate::joker::*;
        let mut g = Game::default();
        let mut splash = Jokers::Splash(Splash::default());
        splash.set_instance_id(1);
        g.jokers.push(splash);
        g.effect_registry
            .register_jokers(g.jokers.clone(), &g.clone());

        let cards = vec![
            Card::new(Value::King, Suit::Heart),
            Card::new(Value::King, Suit::Spade),
            Card::new(Value::Two, Suit::Club),
            Card::new(Value::Three, Suit::Diamond),
            Card::new(Value::Four, Suit::Heart),
        ];
        let hand = SelectHand::new(cards).best_hand().unwrap();

        // Pair base 10 chips / 2 mult. Kings 10 each, kickers 2+3+4.
        // (10 + 10 + 10 + 2 + 3 + 4) * 2 = 78.
        assert_eq!(g.calc_score(hand), 78.0);
    }

    #[test]
    fn test_blueprint_copies_joker_to_the_right() {
        use crate::joker::*;
        let mut g = Game::default();
        let mut blueprint = Jokers::Blueprint(Blueprint::default());
        blueprint.set_instance_id(1);
        let mut joker = Jokers::TheJoker(TheJoker::default());
        joker.set_instance_id(2);
        g.jokers.push(blueprint);
        g.jokers.push(joker);
        g.effect_registry
            .register_jokers(g.jokers.clone(), &g.clone());

        let hand = SelectHand::new(vec![Card::new(Value::Ace, Suit::Heart)])
            .best_hand()
            .unwrap();
        // High Card: (5 + 11) * (1 + 4 + 4) = 144.
        assert_eq!(g.calc_score(hand), 144.0);
    }

    #[test]
    fn test_blueprint_with_nothing_to_the_right_copies_nothing() {
        use crate::joker::*;
        let mut g = Game::default();
        let mut blueprint = Jokers::Blueprint(Blueprint::default());
        blueprint.set_instance_id(1);
        g.jokers.push(blueprint);
        g.effect_registry
            .register_jokers(g.jokers.clone(), &g.clone());

        let hand = SelectHand::new(vec![Card::new(Value::Ace, Suit::Heart)])
            .best_hand()
            .unwrap();
        // High Card: (5 + 11) * 1 = 16.
        assert_eq!(g.calc_score(hand), 16.0);
    }

    #[test]
    fn test_brainstorm_copies_leftmost_joker() {
        use crate::joker::*;
        let mut g = Game::default();
        let mut joker = Jokers::TheJoker(TheJoker::default());
        joker.set_instance_id(1);
        let mut brainstorm = Jokers::Brainstorm(Brainstorm::default());
        brainstorm.set_instance_id(2);
        g.jokers.push(joker);
        g.jokers.push(brainstorm);
        g.effect_registry
            .register_jokers(g.jokers.clone(), &g.clone());

        let hand = SelectHand::new(vec![Card::new(Value::Ace, Suit::Heart)])
            .best_hand()
            .unwrap();
        // High Card: (5 + 11) * (1 + 4 + 4) = 144.
        assert_eq!(g.calc_score(hand), 144.0);
    }

    #[test]
    fn test_seltzer_retriggers_and_decrements_to_zero() {
        use crate::joker::*;
        let mut g = Game::default();
        let mut seltzer = Jokers::Seltzer(Seltzer::default());
        seltzer.set_instance_id(1);
        let mut state = seltzer.state();
        state.counter = 2.0;
        seltzer.set_state(state);
        g.jokers.push(seltzer);
        g.effect_registry
            .register_jokers(g.jokers.clone(), &g.clone());

        let hand = SelectHand::new(vec![Card::new(Value::Ace, Suit::Heart)])
            .best_hand()
            .unwrap();
        // Retrigger while counters remain: (5 + 11 + 11) * 1 = 27.
        assert_eq!(g.calc_score(hand.clone()), 27.0);
        assert_eq!(g.jokers[0].state().counter, 1.0);
        // The last hand still retriggers, then Seltzer destroys itself.
        assert_eq!(g.calc_score(hand.clone()), 27.0);
        assert!(g.jokers.is_empty());
        // Exhausted: (5 + 11) * 1 = 16.
        assert_eq!(g.calc_score(hand), 16.0);
    }

    #[test]
    fn test_smeared_joker_makes_suit_jokers_count_both_colors() {
        use crate::joker::*;
        // Greedy Joker normally only counts Diamonds. With Smeared Joker a
        // Heart also counts as a Diamond.
        let mut g = Game::default();
        let mut greedy = Jokers::GreedyJoker(GreedyJoker::default());
        greedy.set_instance_id(1);
        let mut smeared = Jokers::SmearedJoker(SmearedJoker::default());
        smeared.set_instance_id(2);
        g.jokers.push(greedy);
        g.jokers.push(smeared);
        g.effect_registry
            .register_jokers(g.jokers.clone(), &g.clone());

        let heart = Card::new(Value::Ace, Suit::Heart);
        assert!(g.matches_suit(&heart, Suit::Diamond));
        let hand = SelectHand::new(vec![heart]).best_hand().unwrap();
        // High Card: (5 + 11) * (1 + 3) = 64.
        assert_eq!(g.calc_score(hand), 64.0);
    }

    #[test]
    fn test_four_fingers_and_shortcut_rule_flags_and_classification() {
        use crate::joker::*;
        let mut g = Game::default();
        let mut four = Jokers::FourFingers(FourFingers::default());
        four.set_instance_id(1);
        let mut shortcut = Jokers::Shortcut(Shortcut::default());
        shortcut.set_instance_id(2);
        g.jokers.push(four);
        g.jokers.push(shortcut);
        g.effect_registry
            .register_jokers(g.jokers.clone(), &g.clone());

        let rules = g.hand_rules();
        assert!(rules.four_fingers);
        assert!(rules.shortcut);
        assert!(!rules.smeared);

        // Four-card flush: 35 base + A+K+Q+9 = 40 chips, 4 mult -> 300.
        let flush = vec![
            Card::new(Value::Ace, Suit::Heart),
            Card::new(Value::King, Suit::Heart),
            Card::new(Value::Queen, Suit::Heart),
            Card::new(Value::Nine, Suit::Heart),
        ];
        let hand = SelectHand::new(flush).best_hand_with_rules(rules).unwrap();
        assert_eq!(hand.rank, HandRank::Flush);
        assert_eq!(g.calc_score(hand), 300.0);

        // Gapped straight: 30 base + 2+3+5+6+7 = 23 chips, 4 mult -> 212.
        let straight = vec![
            Card::new(Value::Two, Suit::Heart),
            Card::new(Value::Three, Suit::Diamond),
            Card::new(Value::Five, Suit::Club),
            Card::new(Value::Six, Suit::Spade),
            Card::new(Value::Seven, Suit::Heart),
        ];
        let hand = SelectHand::new(straight)
            .best_hand_with_rules(rules)
            .unwrap();
        assert_eq!(hand.rank, HandRank::Straight);
        assert_eq!(g.calc_score(hand), 212.0);
    }

    #[test]
    fn test_splash_lets_suit_jokers_count_kickers() {
        use crate::joker::*;
        let mut g = Game::default();
        let mut splash = Jokers::Splash(Splash::default());
        splash.set_instance_id(1);
        let mut greedy = Jokers::GreedyJoker(GreedyJoker::default());
        greedy.set_instance_id(2);
        g.jokers.push(splash);
        g.jokers.push(greedy);
        g.effect_registry
            .register_jokers(g.jokers.clone(), &g.clone());

        let cards = vec![
            Card::new(Value::King, Suit::Heart),
            Card::new(Value::King, Suit::Diamond),
            Card::new(Value::Two, Suit::Diamond),
            Card::new(Value::Three, Suit::Diamond),
        ];
        let hand = SelectHand::new(cards).best_hand().unwrap();
        // Pair base 10 + K10+K10+2+3 = 35 chips. Greedy counts all three
        // scored Diamonds: 2 + 9 = 11 mult. 35 * 11 = 385.
        assert_eq!(g.calc_score(hand), 385.0);
    }

    #[test]
    fn test_splash_lets_value_jokers_count_kickers() {
        use crate::joker::*;
        let mut g = Game::default();
        let mut splash = Jokers::Splash(Splash::default());
        splash.set_instance_id(1);
        let mut fibonacci = Jokers::Fibonacci(Fibonacci::default());
        fibonacci.set_instance_id(2);
        g.jokers.push(splash);
        g.jokers.push(fibonacci);
        g.effect_registry
            .register_jokers(g.jokers.clone(), &g.clone());

        let cards = vec![
            Card::new(Value::King, Suit::Heart),
            Card::new(Value::King, Suit::Diamond),
            Card::new(Value::Two, Suit::Club),
        ];
        let hand = SelectHand::new(cards).best_hand().unwrap();
        // Pair base 10 + K10+K10+2 = 32 chips. Fibonacci sees the kicker 2:
        // 2 + 8 = 10 mult. 32 * 10 = 320.
        assert_eq!(g.calc_score(hand), 320.0);
    }

    #[test]
    fn test_half_joker_counts_all_played_cards() {
        use crate::joker::*;
        let mut g = Game::default();
        let mut half = Jokers::HalfJoker(HalfJoker::default());
        half.set_instance_id(1);
        g.jokers.push(half);
        g.effect_registry
            .register_jokers(g.jokers.clone(), &g.clone());

        // Pair plus three kickers: five cards played, so Half Joker must not
        // fire even though only two cards make the pair.
        let cards = vec![
            Card::new(Value::King, Suit::Heart),
            Card::new(Value::King, Suit::Diamond),
            Card::new(Value::Nine, Suit::Club),
            Card::new(Value::Seven, Suit::Spade),
            Card::new(Value::Four, Suit::Heart),
        ];
        let hand = SelectHand::new(cards).best_hand().unwrap();
        // Only the pair scores: (10 + 10 + 10) * 2 = 60. Half Joker must
        // not add its +20 because five cards were played.
        assert_eq!(g.calc_score(hand), 60.0);
    }

    #[test]
    fn test_ride_the_bus_resets_on_face_kicker() {
        use crate::joker::*;
        let mut g = Game::default();
        let mut bus = Jokers::RideTheBus(RideTheBus::default());
        bus.set_instance_id(1);
        g.jokers.push(bus);
        g.effect_registry
            .register_jokers(g.jokers.clone(), &g.clone());

        let with_kicker = vec![
            Card::new(Value::Two, Suit::Heart),
            Card::new(Value::Two, Suit::Diamond),
            Card::new(Value::King, Suit::Club),
        ];
        let hand = SelectHand::new(with_kicker).best_hand().unwrap();
        // Pair of Twos: (10 + 2 + 2) * 2 = 28. The face kicker resets the
        // streak, so no Mult is gained.
        assert_eq!(g.calc_score(hand), 28.0);
        assert_eq!(g.consecutive_hands_without_face_card, 0);

        let pair = vec![
            Card::new(Value::Two, Suit::Heart),
            Card::new(Value::Two, Suit::Diamond),
        ];
        let hand = SelectHand::new(pair).best_hand().unwrap();
        // Pair: (10 + 4) * (2 + 1) = 42.
        assert_eq!(g.calc_score(hand), 42.0);
        assert_eq!(g.consecutive_hands_without_face_card, 1);
    }

    #[test]
    fn test_rule_aware_contains_jokers() {
        use crate::joker::*;
        let mut g = Game::default();
        let mut order = Jokers::TheOrder(TheOrder::default());
        order.set_instance_id(1);
        let mut tribe = Jokers::TheTribe(TheTribe::default());
        tribe.set_instance_id(2);
        let mut shortcut = Jokers::Shortcut(Shortcut::default());
        shortcut.set_instance_id(3);
        let mut four = Jokers::FourFingers(FourFingers::default());
        four.set_instance_id(4);
        g.jokers.push(order);
        g.jokers.push(tribe);
        g.jokers.push(shortcut);
        g.jokers.push(four);
        g.effect_registry
            .register_jokers(g.jokers.clone(), &g.clone());

        let rules = g.hand_rules();
        // Shortcut straight: (30 + 2+3+5+6+7) * (4 * 3) = 53 * 12 = 636.
        let straight = vec![
            Card::new(Value::Two, Suit::Heart),
            Card::new(Value::Three, Suit::Diamond),
            Card::new(Value::Five, Suit::Club),
            Card::new(Value::Six, Suit::Spade),
            Card::new(Value::Seven, Suit::Heart),
        ];
        let hand = SelectHand::new(straight)
            .best_hand_with_rules(rules)
            .unwrap();
        assert_eq!(hand.rank, HandRank::Straight);
        assert_eq!(g.calc_score(hand), 636.0);

        // Four Fingers flush: (35 + 11+10+10+9) * (4 * 2) = 75 * 8 = 600.
        let flush = vec![
            Card::new(Value::Ace, Suit::Heart),
            Card::new(Value::King, Suit::Heart),
            Card::new(Value::Queen, Suit::Heart),
            Card::new(Value::Nine, Suit::Heart),
        ];
        let hand = SelectHand::new(flush).best_hand_with_rules(rules).unwrap();
        assert_eq!(hand.rank, HandRank::Flush);
        assert_eq!(g.calc_score(hand), 600.0);
    }

    #[test]
    fn test_midas_mask_with_splash_gilds_kicker_faces() {
        use crate::joker::*;
        let mut g = Game::default();
        let mut midas = Jokers::MidasMask(MidasMask::default());
        midas.set_instance_id(1);
        let mut splash = Jokers::Splash(Splash::default());
        splash.set_instance_id(2);
        g.jokers.push(midas);
        g.jokers.push(splash);
        g.effect_registry
            .register_jokers(g.jokers.clone(), &g.clone());

        let cards = vec![
            Card::new(Value::King, Suit::Heart),
            Card::new(Value::King, Suit::Diamond),
            Card::new(Value::Queen, Suit::Club),
        ];
        g.available = Available::from_cards(cards.iter().map(|card| (*card, false)).collect());
        let hand = SelectHand::new(cards).best_hand().unwrap();
        // All three cards score under Splash, so the Queen kicker becomes
        // Gold before scoring. Pair: 10 + 10+10+10 = 40 chips, 2 mult = 80.
        // Gold cards pay $3 at end of round, not per hand, so money is 0.
        assert_eq!(g.calc_score(hand), 80.0);
        // The Queen kicker was not part of the made hand, but it did score.
        assert_eq!(g.available.cards()[2].enhancement, Some(Enhancement::Gold));
    }

    #[test]
    fn test_blueprint_copies_seltzer_without_double_decrementing() {
        use crate::joker::*;
        let mut g = Game::default();
        let mut blueprint = Jokers::Blueprint(Blueprint::default());
        blueprint.set_instance_id(1);
        let mut seltzer = Jokers::Seltzer(Seltzer::default());
        seltzer.set_instance_id(2);
        let mut state = seltzer.state();
        state.counter = 10.0;
        seltzer.set_state(state);
        g.jokers.push(blueprint);
        g.jokers.push(seltzer);
        g.effect_registry
            .register_jokers(g.jokers.clone(), &g.clone());

        let hand = SelectHand::new(vec![Card::new(Value::Ace, Suit::Heart)])
            .best_hand()
            .unwrap();
        // Three triggers (Seltzer + copied Seltzer): (5 + 11*3) * 1 = 38.
        assert_eq!(g.calc_score(hand.clone()), 38.0);
        // The copied retrigger must not decrement the counter twice.
        assert_eq!(g.jokers[1].state().counter, 9.0);
        assert_eq!(g.calc_score(hand), 38.0);
        assert_eq!(g.jokers[1].state().counter, 8.0);
    }

    #[test]
    fn test_joker_stencil_counts_its_own_slot() {
        let card = Card::new(Value::Ace, Suit::Heart);
        let hand = SelectHand::new(vec![card]).best_hand().unwrap();

        let mut g = Game::default();
        g.jokers = vec![Jokers::JokerStencil(crate::joker::JokerStencil::default())];
        g.effect_registry
            .register_jokers(g.jokers.clone(), &g.clone());

        // 5 slots, 1 Stencil -> 4 empty + its own slot = X5. (5 + 11) * 5 = 80.
        assert_eq!(g.calc_score(hand), 80.0);
    }

    #[test]
    fn test_empty_hand_and_deck_loses_blind() {
        let mut g = Game {
            stage: Stage::Blind(Blind::Small),
            required_score_override: Some(300.0),
            ..Default::default()
        };
        g.available = Available::default();
        g.deck = Deck::new();

        g.check_out_of_cards();

        assert_eq!(g.stage, Stage::End(End::Lose));
    }

    #[test]
    fn test_playing_last_card_with_empty_deck_loses_blind() {
        let mut g = Game {
            stage: Stage::Blind(Blind::Small),
            required_score_override: Some(9999.0),
            ..Default::default()
        };
        g.deck = Deck::new();
        g.plays = 4;

        let card = Card::new(Value::Ace, Suit::Heart);
        g.available = Available::from_cards(vec![(card, false)]);
        g.select_card(card).expect("select the only card");
        g.play_selected().expect("play the only card");

        assert_eq!(g.stage, Stage::End(End::Lose));
    }

    #[test]
    fn test_seal_gold_scored() {
        // Gold Seal: $3 when this card is played and scores (score itself unaffected)
        let mut g = Game::default();
        let mut ace = Card::new(Value::Ace, Suit::Spade);
        ace.seal = Some(Seal::Gold);
        let hand = SelectHand::new(vec![ace]).best_hand().unwrap();
        assert_eq!(g.calc_score(hand), 16.0);
        assert_eq!(g.money, 3);
    }

    #[test]
    fn test_seal_red_retrigger_played() {
        // Red Seal: retrigger this card's played abilities.
        // High card Ace, chips scored twice: (5 + 11 + 11) * 1 = 27
        let mut g = Game::default();
        let mut ace = Card::new(Value::Ace, Suit::Spade);
        ace.seal = Some(Seal::Red);
        let hand = SelectHand::new(vec![ace]).best_hand().unwrap();
        assert_eq!(g.calc_score(hand), 27.0);
    }

    #[test]
    fn test_seal_red_retrigger_gold_held() {
        // Gold+Red held pays at round end (twice), not during scoring.
        let mut g = Game::default();
        let mut gold_red = Card::new(Value::Two, Suit::Heart);
        gold_red.enhancement = Some(Enhancement::Gold);
        gold_red.seal = Some(Seal::Red);
        g.available.extend(vec![gold_red]);
        let ace = Card::new(Value::Ace, Suit::Spade);
        let hand = SelectHand::new(vec![ace]).best_hand().unwrap();
        g.calc_score(hand);
        assert_eq!(g.money, 0);
        g.handle_round_end();
        assert_eq!(g.money, 6);
    }

    #[test]
    fn test_seal_red_retrigger_steel_held() {
        // Pair of Kings scored; held Steel+Red King retriggers its Mult bonus twice.
        // Pair level 1: chips=10, mult=2; both Kings score: chips=30
        // Steel triggers twice: mult 2 -> 3 -> 4.5
        // score = 30 * 4.5 = 135
        let mut g = Game::default();
        let king1 = Card::new(Value::King, Suit::Heart);
        let king2 = Card::new(Value::King, Suit::Diamond);
        let mut steel_red_king = Card::new(Value::King, Suit::Spade);
        steel_red_king.enhancement = Some(Enhancement::Steel);
        steel_red_king.seal = Some(Seal::Red);
        g.available.extend(vec![steel_red_king]);
        let hand = SelectHand::new(vec![king1, king2]).best_hand().unwrap();
        assert_eq!(g.calc_score(hand), 135.0);
    }

    #[test]
    fn test_stone_kicker_red_seal_retrigger() {
        // [Ace, Stone+Red Seal] -> High Card Ace; stone kicker retriggers twice.
        // (5 + 11 + 50 + 50) * 1 = 116
        let mut g = Game::default();
        let ace = Card::new(Value::Ace, Suit::Heart);
        let mut stone = Card::new(Value::Two, Suit::Diamond);
        stone.enhancement = Some(Enhancement::Stone);
        stone.seal = Some(Seal::Red);
        let hand = SelectHand::new(vec![ace, stone]).best_hand().unwrap();
        assert_eq!(g.calc_score(hand), 116.0);
    }

    #[test]
    fn test_hanging_chad_retriggers_first_played_card() {
        use crate::joker::*;
        // [Ace, Stone], Ace first -> Ace retriggers 3x, stone kicker only 1x.
        // (5 + 11*3 + 50) * 1 = 88
        let mut g = Game::default();
        g.jokers.push(Jokers::HangingChad(HangingChad::default()));
        let jokers = g.jokers.clone();
        g.effect_registry.register_jokers(jokers, &g.clone());
        let ace = Card::new(Value::Ace, Suit::Heart);
        let mut stone = Card::new(Value::Two, Suit::Diamond);
        stone.enhancement = Some(Enhancement::Stone);
        let hand = SelectHand::new(vec![ace, stone]).best_hand().unwrap();
        assert_eq!(g.calc_score(hand), 88.0);
    }

    #[test]
    fn test_hanging_chad_stone_kicker_competes_for_first() {
        use crate::joker::*;
        // Same cards as above, stone selected first this time -> the stone
        // kicker gets HangingChad's retrigger instead of the Ace.
        // (5 + 11 + 50*3) * 1 = 166
        let mut g = Game::default();
        g.jokers.push(Jokers::HangingChad(HangingChad::default()));
        let jokers = g.jokers.clone();
        g.effect_registry.register_jokers(jokers, &g.clone());
        let mut stone = Card::new(Value::Two, Suit::Diamond);
        stone.enhancement = Some(Enhancement::Stone);
        let ace = Card::new(Value::Ace, Suit::Heart);
        let hand = SelectHand::new(vec![stone, ace]).best_hand().unwrap();
        assert_eq!(g.calc_score(hand), 166.0);
    }

    #[test]
    fn test_dusk_no_retrigger_with_plays_remaining() {
        use crate::joker::*;
        let mut g = Game::default();
        g.jokers.push(Jokers::Dusk(Dusk::default()));
        let jokers = g.jokers.clone();
        g.effect_registry.register_jokers(jokers, &g.clone());
        g.plays = 1;
        let ace = Card::new(Value::Ace, Suit::Heart);
        let hand = SelectHand::new(vec![ace]).best_hand().unwrap();
        assert_eq!(g.calc_score(hand), 16.0);
    }

    #[test]
    fn test_dusk_retriggers_on_final_hand() {
        use crate::joker::*;
        // Same hand as above, but this is the last play of the round:
        // (5 + 11 + 11) * 1 = 27
        let mut g = Game::default();
        g.jokers.push(Jokers::Dusk(Dusk::default()));
        let jokers = g.jokers.clone();
        g.effect_registry.register_jokers(jokers, &g.clone());
        g.plays = 0;
        let ace = Card::new(Value::Ace, Suit::Heart);
        let hand = SelectHand::new(vec![ace]).best_hand().unwrap();
        assert_eq!(g.calc_score(hand), 27.0);
    }

    #[test]
    fn test_hack_retriggers_only_low_ranks() {
        use crate::joker::*;
        // Two Pair (Threes + Kings): Hack retriggers each Three, not the Kings.
        let cards = vec![
            Card::new(Value::Three, Suit::Heart),
            Card::new(Value::Three, Suit::Diamond),
            Card::new(Value::King, Suit::Spade),
            Card::new(Value::King, Suit::Club),
        ];

        let mut base_game = Game::default();
        let base_hand = SelectHand::new(cards.clone()).best_hand().unwrap();
        let base = base_game.calc_score(base_hand);

        let mut g = Game::default();
        g.jokers.push(Jokers::Hack(Hack::default()));
        let jokers = g.jokers.clone();
        g.effect_registry.register_jokers(jokers, &g.clone());
        let hand = SelectHand::new(cards).best_hand().unwrap();
        // Each Three retriggers once more: +3 chips * 2 cards = +6 chips,
        // scaled by TwoPair's X2 mult -> +12 final score.
        assert_eq!(g.calc_score(hand), base + 12.0);
    }

    #[test]
    fn test_sock_and_buskin_retriggers_only_face_cards() {
        use crate::joker::*;
        // Two Pair (Jacks + Fours): SockAndBuskin retriggers each Jack, not the Fours.
        let cards = vec![
            Card::new(Value::Jack, Suit::Heart),
            Card::new(Value::Jack, Suit::Diamond),
            Card::new(Value::Four, Suit::Spade),
            Card::new(Value::Four, Suit::Club),
        ];

        let mut base_game = Game::default();
        let base_hand = SelectHand::new(cards.clone()).best_hand().unwrap();
        let base = base_game.calc_score(base_hand);

        let mut g = Game::default();
        g.jokers
            .push(Jokers::SockAndBuskin(SockAndBuskin::default()));
        let jokers = g.jokers.clone();
        g.effect_registry.register_jokers(jokers, &g.clone());
        let hand = SelectHand::new(cards).best_hand().unwrap();
        // Each Jack retriggers once more: +10 chips * 2 cards = +20 chips,
        // scaled by TwoPair's X2 mult -> +40 final score.
        assert_eq!(g.calc_score(hand), base + 40.0);
    }

    #[test]
    fn test_mime_retriggers_held_steel() {
        use crate::joker::*;
        // Same math as test_seal_red_retrigger_steel_held (135), Mime instead of Red Seal:
        // mult 2 -> 3 -> 4.5; score = 30 * 4.5 = 135
        let mut g = Game::default();
        g.jokers.push(Jokers::Mime(Mime::default()));
        let jokers = g.jokers.clone();
        g.effect_registry.register_jokers(jokers, &g.clone());
        let king1 = Card::new(Value::King, Suit::Heart);
        let king2 = Card::new(Value::King, Suit::Diamond);
        let mut steel_king = Card::new(Value::King, Suit::Spade);
        steel_king.enhancement = Some(Enhancement::Steel);
        g.available.extend(vec![steel_king]);
        let hand = SelectHand::new(vec![king1, king2]).best_hand().unwrap();
        assert_eq!(g.calc_score(hand), 135.0);
    }

    #[test]
    fn test_seal_purple_discard_creates_tarot() {
        // Purple Seal: creates a Tarot card when this card is discarded.
        let mut g = Game::default();
        g.deal();
        let card = g.available.cards()[0];
        g.mutate_card(card.id, |c| c.seal = Some(Seal::Purple));
        let card = g.available.cards()[0];
        g.select_card(card).expect("can select card");

        assert_eq!(g.consumables.len(), 0);
        g.discard_selected().expect("can discard");
        assert_eq!(g.consumables.len(), 1);
        assert!(matches!(g.consumables[0], Consumable::Tarot(_)));
    }

    #[test]
    fn test_seal_purple_discard_respects_slots() {
        let mut g = Game::default();
        g.config.consumable_slots = 0;
        g.deal();
        let card = g.available.cards()[0];
        g.mutate_card(card.id, |c| c.seal = Some(Seal::Purple));
        let card = g.available.cards()[0];
        g.select_card(card).expect("can select card");

        g.discard_selected().expect("can discard");
        assert_eq!(g.consumables.len(), 0);
    }

    #[test]
    fn test_seal_blue_round_end_creates_planet() {
        // Blue Seal: creates a Planet card if held in hand when the round ends.
        let mut g = Game::default();
        g.start();
        g.stage = Stage::Blind(Blind::Small);
        g.blind = Some(Blind::Small);
        g.deal();

        let held_card = g.available.cards()[7];
        g.mutate_card(held_card.id, |c| c.seal = Some(Seal::Blue));
        for card in g.available.cards()[0..5].to_vec() {
            g.available.select_card(card).expect("can select card");
        }
        assert_eq!(g.available.selected().len(), 5);

        g.score += g.required_score();
        assert_eq!(g.consumables.len(), 0);
        g.play_selected().expect("can play selected");

        assert_eq!(g.consumables.len(), 1);
        assert!(matches!(g.consumables[0], Consumable::Planet(_)));
    }

    #[test]
    fn test_seal_blue_does_not_fire_before_blind_cleared() {
        let mut g = Game::default();
        g.start();
        g.stage = Stage::Blind(Blind::Small);
        g.blind = Some(Blind::Small);
        g.deal();

        let held_card = g.available.cards()[7];
        g.mutate_card(held_card.id, |c| c.seal = Some(Seal::Blue));
        for card in g.available.cards()[0..5].to_vec() {
            g.available.select_card(card).expect("can select card");
        }
        // score not bumped past required_score() - blind stays open
        g.play_selected().expect("can play selected");

        assert_eq!(g.consumables.len(), 0);
    }

    #[test]
    fn test_edition_foil() {
        // High card Ace with Foil: (5 + 11 + 50) * 1 = 66
        let mut g = Game::default();
        let mut ace = Card::new(Value::Ace, Suit::Heart);
        ace.edition = Edition::Foil;
        let hand = SelectHand::new(vec![ace]).best_hand().unwrap();
        assert_eq!(g.calc_score(hand), 66.0);
    }

    #[test]
    fn test_edition_holographic() {
        // High card Ace with Holographic: (5 + 11) * (1 + 10) = 176
        let mut g = Game::default();
        let mut ace = Card::new(Value::Ace, Suit::Heart);
        ace.edition = Edition::Holographic;
        let hand = SelectHand::new(vec![ace]).best_hand().unwrap();
        assert_eq!(g.calc_score(hand), 176.0);
    }

    #[test]
    fn test_edition_polychrome() {
        // Pair of Kings, second King has Polychrome
        // Pair level 1: chips=10, mult=2
        // king1: chips += 10; king2 (poly): chips += 10, mult = floor(2*1.5) = 3
        // score = (10+10+10) * 3 = 90
        let mut g = Game::default();
        let king = Card::new(Value::King, Suit::Heart);
        let mut poly_king = Card::new(Value::King, Suit::Diamond);
        poly_king.edition = Edition::Polychrome;
        let hand = SelectHand::new(vec![king, poly_king]).best_hand().unwrap();
        assert_eq!(g.calc_score(hand), 90.0);
    }

    #[test]
    fn test_joker_edition_foil() {
        use crate::joker::Jokers;
        use balatro_types::joker::TheJoker;
        let ace = Card::new(Value::Ace, Suit::Heart);
        let hand = SelectHand::new(vec![ace]).best_hand().unwrap();

        // TheJoker Base: (5+11)*(1+4) = 80
        let mut g = Game {
            stage: Stage::Blind(Blind::Small),
            ..Default::default()
        };
        let mut j = Jokers::TheJoker(TheJoker::default());
        j.set_edition(Edition::Foil);
        g.money += 1000;
        g.stage = Stage::Shop();
        g.shop.jokers.push(j.clone().into());
        g.buy_joker(j).unwrap();
        g.stage = Stage::Blind(Blind::Small);
        // Foil fires before TheJoker: chips += 50, then +4 mult
        // (5+11+50) * (1+4) = 66 * 5 = 330
        assert_eq!(g.calc_score(hand), 330.0);
    }

    #[test]
    fn test_joker_edition_holographic() {
        use crate::joker::Jokers;
        use balatro_types::joker::TheJoker;
        let ace = Card::new(Value::Ace, Suit::Heart);
        let hand = SelectHand::new(vec![ace]).best_hand().unwrap();

        let mut g = Game {
            stage: Stage::Blind(Blind::Small),
            ..Default::default()
        };
        let mut j = Jokers::TheJoker(TheJoker::default());
        j.set_edition(Edition::Holographic);
        g.money += 1000;
        g.stage = Stage::Shop();
        g.shop.jokers.push(j.clone().into());
        g.buy_joker(j).unwrap();
        g.stage = Stage::Blind(Blind::Small);
        // Holo fires before TheJoker: mult += 10, then +4 mult
        // (5+11) * (1+10+4) = 16 * 15 = 240
        assert_eq!(g.calc_score(hand), 240.0);
    }

    #[test]
    fn test_joker_edition_polychrome() {
        use crate::joker::Jokers;
        use balatro_types::joker::TheJoker;
        let ace = Card::new(Value::Ace, Suit::Heart);
        let hand = SelectHand::new(vec![ace]).best_hand().unwrap();

        let mut g = Game {
            stage: Stage::Blind(Blind::Small),
            ..Default::default()
        };
        let mut j = Jokers::TheJoker(TheJoker::default());
        j.set_edition(Edition::Polychrome);
        g.money += 1000;
        g.stage = Stage::Shop();
        g.shop.jokers.push(j.clone().into());
        g.buy_joker(j).unwrap();
        g.stage = Stage::Blind(Blind::Small);
        // TheJoker fires (+4 mult), then Polychrome x1.5: (1+4)*1.5 = 7.5
        // (5+11) * 7.5 = 120
        assert_eq!(g.calc_score(hand), 120.0);
    }

    #[test]
    fn test_joker_edition_negative_buy_increases_slots() {
        use crate::joker::Jokers;
        use balatro_types::joker::TheJoker;
        let mut g = Game::default();
        let slots_before = g.config.joker_slots;

        g.money += 1000;
        g.stage = Stage::Shop();
        let mut j = Jokers::TheJoker(TheJoker::default());
        j.set_edition(Edition::Negative);
        g.shop.jokers.push(j.clone().into());
        g.buy_joker(j).unwrap();

        assert_eq!(g.config.joker_slots, slots_before + 1);
    }

    #[test]
    fn test_joker_edition_negative_sell_decreases_slots() {
        use crate::joker::Jokers;
        use balatro_types::joker::TheJoker;
        let mut g = Game::default();
        let slots_before = g.config.joker_slots;

        g.money += 1000;
        g.stage = Stage::Shop();
        let mut j = Jokers::TheJoker(TheJoker::default());
        j.set_edition(Edition::Negative);
        g.shop.jokers.push(j.clone().into());
        g.buy_joker(j).unwrap();
        assert_eq!(g.config.joker_slots, slots_before + 1);

        g.sell_joker(0).unwrap();
        assert_eq!(g.config.joker_slots, slots_before);
    }

    #[test]
    fn test_destroy_card() {
        let mut g = Game::default();
        g.deal();
        let card = g.available.cards()[0];
        let available_before = g.available.cards().len();
        g.destroy_card(card.id);
        assert_eq!(g.available.cards().len(), available_before - 1);
        assert!(g.available.cards().iter().all(|c| c.id != card.id));
    }

    #[test]
    fn test_joker_state_mut_finds_by_instance_id() {
        use crate::joker::Jokers;
        use balatro_types::joker::TheJoker;

        let mut g = Game::default();
        let mut joker = Jokers::TheJoker(TheJoker::default());
        joker.set_instance_id(7);
        g.jokers.push(joker);

        let state = g.joker_state_mut(7).expect("joker with id 7 exists");
        state.counter = 3.5;

        assert_eq!(g.jokers[0].state().counter, 3.5);
    }

    #[test]
    fn test_joker_state_mut_missing_id_returns_none() {
        use crate::joker::Jokers;
        use balatro_types::joker::TheJoker;

        let mut g = Game::default();
        let mut joker = Jokers::TheJoker(TheJoker::default());
        joker.set_instance_id(7);
        g.jokers.push(joker);

        assert!(g.joker_state_mut(999).is_none());
    }

    #[cfg(feature = "serde")]
    #[test]
    fn test_to_from_json_roundtrip() {
        let mut g = Game::default();
        g.start();
        let json = g.to_json().expect("serialize");
        let g2 = Game::from_json(&json).expect("deserialize");
        assert_eq!(g2.stage, g.stage);
        assert_eq!(g2.ante_current, g.ante_current);
        assert_eq!(g2.plays, g.plays);
        assert_eq!(g2.discards_remaining, g.discards_remaining);
        assert_eq!(g2.money, g.money);
        assert_eq!(g2.available.cards().len(), g.available.cards().len());
        assert_eq!(g2.deck.len(), g.deck.len());
    }

    #[cfg(feature = "serde")]
    #[test]
    fn test_from_json_restores_effect_registry() {
        use crate::joker::Jokers;
        use balatro_types::joker::HangingChad;
        let mut g = Game::default();
        g.start();
        let joker = Jokers::HangingChad(HangingChad::default());
        g.jokers.push(joker);
        let jokers = g.jokers.clone();
        g.effect_registry.register_jokers(jokers, &g.clone());
        assert!(!g.effect_registry.trigger_count_played.is_empty());

        let json = g.to_json().expect("serialize");
        let g2 = Game::from_json(&json).expect("deserialize");
        assert_eq!(g2.jokers.len(), 1);
        assert!(!g2.effect_registry.trigger_count_played.is_empty());
    }

    #[cfg(feature = "serde")]
    #[test]
    fn test_from_json_backfills_missing_current_boss() {
        let mut g = Game::default();
        g.start();
        assert!(g.current_boss.is_some());

        // Simulate a save written before `current_boss` existed by stripping
        // the field out of the serialized JSON.
        let mut value: serde_json::Value =
            serde_json::from_str(&g.to_json().expect("serialize")).expect("parse");
        value
            .as_object_mut()
            .expect("game serializes to an object")
            .remove("current_boss");
        let json = serde_json::to_string(&value).expect("reserialize");

        let g2 = Game::from_json(&json).expect("deserialize");
        assert!(g2.current_boss.is_some());
    }

    #[cfg(feature = "serde")]
    #[test]
    fn test_from_json_invalid() {
        let result = Game::from_json("not valid json");
        assert!(result.is_err());
    }

    #[cfg(feature = "serde")]
    #[test]
    fn test_from_json_advances_id_counter_past_loaded_ids() {
        let mut g = Game::default();
        let mut high_id_card = Card::new(Value::King, Suit::Spade);
        high_id_card.id = 999_999;
        g.deck.push(high_id_card);

        let json = g.to_json().expect("serialize");
        let _g2 = Game::from_json(&json).expect("deserialize");

        // Card::new() after loading must not collide with the loaded id.
        let new_card = Card::new(Value::Two, Suit::Heart);
        assert!(new_card.id > 999_999);
    }

    #[test]
    fn test_glass_shatter_preserves_hand_size() {
        let mut g = Game::default();
        g.start();
        g.stage = Stage::Blind(Blind::Small);
        g.blind = Some(Blind::Small);

        // Replace available with controlled cards so we have exactly one glass card.
        // Use mixed values/suits to ensure the hand scores below the blind threshold
        // so clear_blind() / deal() is not triggered mid-test.
        g.available.empty();
        // Glass card is ace (highest) so it's selected as the high card and scores.
        // high card ace scores (5+11)*2 = 32, below 300 small blind threshold.
        let mut glass = Card::new(Value::Ace, Suit::Heart);
        glass.enhancement = Some(Enhancement::Glass);
        let glass_id = glass.id;
        let others = vec![
            Card::new(Value::Two, Suit::Club),
            Card::new(Value::Four, Suit::Diamond),
            Card::new(Value::Six, Suit::Spade),
            Card::new(Value::Eight, Suit::Club),
            Card::new(Value::Ten, Suit::Diamond),
            Card::new(Value::Queen, Suit::Spade),
        ];
        let mut hand_cards = vec![glass];
        hand_cards.extend(others);
        g.available.extend(hand_cards);
        // The controlled hand is the round's hand limit for this test.
        g.config.available = g.available.cards().len();

        let hand_size_before = g.available.cards().len();

        // Force 100% shatter probability (only needs to be 4 but overkill is ok)
        g.prob_mult = 100;

        // Select glass + 4 others (5-card hand)
        let to_select: Vec<Card> = g.available.cards().into_iter().take(5).collect();
        for card in to_select {
            g.available.select_card(card).expect("select card");
        }

        g.play_selected().expect("play selected");

        // Hand size must be unchanged
        assert_eq!(g.available.cards().len(), hand_size_before);
        // Glass card must be permanently gone (not hiding in discarded to return next deal)
        assert!(g.discarded.iter().all(|c| c.id != glass_id));
    }

    #[test]
    fn test_targeting_tarot_in_blind_invalid_selection_preserves_consumable() {
        let mut g = Game::default();
        g.start();
        g.stage = Stage::Blind(Blind::Small);
        g.blind = Some(Blind::Small);
        g.deal();
        // no cards selected — Magician needs at least 1
        g.consumables = vec![Consumable::Tarot(Tarot::Magician)];
        let res = g.use_consumable(Consumable::Tarot(Tarot::Magician));
        assert!(matches!(res, Err(GameError::InvalidAction)));
        assert_eq!(g.consumables.len(), 1);
        assert!(g.consumables.contains(&Consumable::Tarot(Tarot::Magician)));
    }

    #[test]
    fn test_targeting_tarot_in_blind_too_many_selected_preserves_consumable() {
        let mut g = Game::default();
        g.start();
        g.stage = Stage::Blind(Blind::Small);
        g.blind = Some(Blind::Small);
        g.deal();
        // Lovers accepts exactly 1 — select 2 to exceed max
        let cards = g.available.cards();
        g.available.select_card(cards[0]).unwrap();
        g.available.select_card(cards[1]).unwrap();
        g.consumables = vec![Consumable::Tarot(Tarot::Lovers)];
        let res = g.use_consumable(Consumable::Tarot(Tarot::Lovers));
        assert!(matches!(res, Err(GameError::InvalidAction)));
        assert_eq!(g.consumables.len(), 1);
    }

    #[test]
    fn test_sell_joker() {
        use crate::joker::Jokers;
        use balatro_types::joker::TheJoker;
        let mut g = Game::default();
        g.start();
        g.stage = Stage::Shop();
        g.money = 0;
        let joker = Jokers::TheJoker(TheJoker::default());
        let sell_value = joker.sell_value();
        g.jokers.push(joker);
        assert_eq!(g.jokers.len(), 1);

        g.sell_joker(0).expect("sell joker");
        assert_eq!(g.jokers.len(), 0);
        assert_eq!(g.money, sell_value);
    }

    #[test]
    fn test_sell_joker_invalid_index() {
        let mut g = Game::default();
        g.start();
        g.stage = Stage::Shop();
        let res = g.sell_joker(0);
        assert!(matches!(res, Err(GameError::InvalidAction)));
    }

    #[test]
    fn test_sell_joker_invalid_stage() {
        use crate::joker::Jokers;
        use balatro_types::joker::TheJoker;
        let mut g = Game::default();
        g.start();
        g.stage = Stage::End(crate::stage::End::Win);
        g.jokers.push(Jokers::TheJoker(TheJoker::default()));
        let res = g.sell_joker(0);
        assert!(matches!(res, Err(GameError::InvalidStage)));
    }

    #[test]
    fn test_sell_joker_during_blind() {
        use crate::joker::Jokers;
        use balatro_types::joker::TheJoker;
        let mut g = Game::default();
        g.start();
        g.stage = Stage::Blind(Blind::Small);
        g.blind = Some(Blind::Small);
        g.money = 0;
        let joker = Jokers::TheJoker(TheJoker::default());
        let sell_value = joker.sell_value();
        g.jokers.push(joker);

        g.sell_joker(0).expect("sell joker during blind");
        assert_eq!(g.jokers.len(), 0);
        assert_eq!(g.money, sell_value);
    }

    #[test]
    fn test_sell_luchador_disables_boss_only_for_itself() {
        use crate::joker::Jokers;
        use balatro_types::joker::{Luchador, TheJoker};
        let mut g = Game::default();
        g.start();
        g.stage = Stage::Shop();
        g.jokers.push(Jokers::TheJoker(TheJoker::default()));
        g.jokers.push(Jokers::Luchador(Luchador::default()));

        // Selling an unrelated joker must not trigger Luchador's OnSell effect.
        g.sell_joker(0).expect("sell plain joker");
        assert!(!g.boss_disabled_by_luchador);

        g.sell_joker(0).expect("sell luchador");
        assert!(g.boss_disabled_by_luchador);
    }

    #[test]
    fn test_sell_luchador_restores_water_boss_discards_via_handle_action() {
        use crate::joker::Jokers;
        use balatro_types::joker::Luchador;
        let mut g = Game {
            current_boss: Some(BossBlind::Water),
            blind: Some(Blind::Boss),
            stage: Stage::Blind(Blind::Boss),
            discards_remaining: 4,
            jokers: vec![Jokers::Luchador(Luchador::default())],
            ..Default::default()
        };
        assert_eq!(g.discards(), 0);

        g.handle_action(Action::SellJoker(0))
            .expect("sell luchador via handle_action");
        assert_eq!(g.discards(), 4);
    }

    #[test]
    fn test_sell_consumable() {
        use crate::planet::Planets;
        let mut g = Game::default();
        g.start();
        g.stage = Stage::Shop();
        g.money = 0;
        let c = Consumable::Planet(Planets::Mercury);
        let sell_value = c.sell_value();
        g.consumables.push(c);
        assert_eq!(g.consumables.len(), 1);

        g.sell_consumable(0).expect("sell consumable");
        assert_eq!(g.consumables.len(), 0);
        assert_eq!(g.money, sell_value);
    }

    #[test]
    fn test_sell_consumable_invalid_index() {
        let mut g = Game::default();
        g.start();
        g.stage = Stage::Shop();
        let res = g.sell_consumable(0);
        assert!(matches!(res, Err(GameError::InvalidAction)));
    }

    #[test]
    fn test_sell_consumable_invalid_stage() {
        let mut g = Game::default();
        g.start();
        g.stage = Stage::End(crate::stage::End::Win);
        g.consumables
            .push(Consumable::Tarot(crate::tarot::Tarot::Fool));
        let res = g.sell_consumable(0);
        assert!(matches!(res, Err(GameError::InvalidStage)));
    }

    #[test]
    fn test_sell_joker_during_tarot_hand() {
        use crate::joker::Jokers;
        use balatro_types::joker::TheJoker;
        let mut g = Game::default();
        g.start();
        g.stage = Stage::TarotHand(Tarot::Magician);
        g.money = 0;
        let joker = Jokers::TheJoker(TheJoker::default());
        let sell_value = joker.sell_value();
        g.jokers.push(joker);

        g.sell_joker(0).expect("sell joker during tarot hand");
        assert_eq!(g.jokers.len(), 0);
        assert_eq!(g.money, sell_value);
    }

    #[test]
    fn test_sell_consumable_during_tarot_hand() {
        use crate::planet::Planets;
        let mut g = Game::default();
        g.start();
        g.stage = Stage::TarotHand(Tarot::Magician);
        g.money = 0;
        let c = Consumable::Planet(Planets::Mercury);
        let sell_value = c.sell_value();
        g.consumables.push(c);

        g.sell_consumable(0)
            .expect("sell consumable during tarot hand");
        assert_eq!(g.consumables.len(), 0);
        assert_eq!(g.money, sell_value);
    }

    #[test]
    fn test_sell_joker_removes_effects() {
        use crate::joker::Jokers;
        use balatro_types::joker::HangingChad;
        let mut g = Game::default();
        g.start();
        g.stage = Stage::Shop();
        let joker = Jokers::HangingChad(HangingChad::default());
        g.jokers.push(joker);
        let jokers = g.jokers.clone();
        g.effect_registry.register_jokers(jokers, &g.clone());
        assert!(!g.effect_registry.trigger_count_played.is_empty());

        g.sell_joker(0).expect("sell joker");
        assert!(g.effect_registry.trigger_count_played.is_empty());
    }

    #[test]
    fn test_buy_pack() {
        use crate::pack::{Pack, PackCategory, PackSize};
        use crate::planet::Planets;
        let mut g = Game::default();
        g.start();
        g.stage = Stage::Shop();
        g.money = 100;
        let pack = Pack {
            category: PackCategory::Celestial,
            size: PackSize::Normal,
            contents: vec![PackContent::Planet(Planets::Mercury)],
        };
        let cost = pack.cost();
        let picks = pack.picks_allowed();
        g.shop.packs.push(pack.clone().into());
        g.buy_pack(pack).expect("buy pack");
        assert_eq!(g.stage, Stage::PackOpen());
        assert_eq!(g.money, 100 - cost);
        let state = g.open_pack.as_ref().expect("open pack state");
        assert_eq!(state.picks_remaining, picks);
    }

    #[test]
    fn test_skip_pack() {
        let mut g = Game::default();
        g.start();
        g.open_pack = Some(OpenPackState {
            picks_remaining: 1,
            description: String::new(),
            contents: vec![],
        });
        g.stage = Stage::PackOpen();
        g.skip_pack().expect("skip pack");
        assert_eq!(g.stage, Stage::Shop());
        assert!(g.open_pack.is_none());
    }

    #[test]
    fn test_skip_blind_small() {
        let mut g = Game::default();
        g.start();
        assert!(g.tags.is_empty());
        g.skip_blind(Blind::Small).expect("skip small blind");
        assert_eq!(g.blind, Some(Blind::Small));
        assert_eq!(g.stage, Stage::PreBlind());
        assert_eq!(g.tags.len(), 1);
    }

    #[test]
    fn test_skip_blind_wrong_blind() {
        let mut g = Game::default();
        g.start();
        // Game just started, next expected blind is Small, not Big
        let res = g.skip_blind(Blind::Big);
        assert!(matches!(res, Err(GameError::InvalidBlind)));
    }

    #[test]
    fn test_skip_blind_boss_rejected() {
        let mut g = Game::default();
        g.start();
        g.blind = Some(Blind::Big);
        let res = g.skip_blind(Blind::Boss);
        assert!(matches!(res, Err(GameError::InvalidBlind)));
    }

    #[test]
    fn test_skip_blind_wrong_stage() {
        let mut g = Game::default();
        g.start();
        g.stage = Stage::Shop();
        let res = g.skip_blind(Blind::Small);
        assert!(matches!(res, Err(GameError::InvalidStage)));
    }

    #[test]
    fn test_skip_blind_draws_a_real_tag() {
        let mut g = Game::default();
        g.start();
        let expected = g.small_blind_tag;
        g.skip_blind(Blind::Small).expect("skip small blind");
        assert_eq!(g.tags[0].tag, expected);
    }

    #[test]
    fn test_ante_tags_exist_from_game_start() {
        let g = Game::default();
        assert!(g.skip_tag(Blind::Small).is_some());
        assert!(g.skip_tag(Blind::Big).is_some());
        assert!(g.skip_tag(Blind::Boss).is_none());
    }

    #[test]
    fn test_ante_tags_redrawn_after_boss_defeated() {
        let mut g = Game {
            stage: Stage::Blind(Blind::Boss),
            blind: Some(Blind::Boss),
            ..Default::default()
        };
        let ante_before = g.ante_current;
        g.handle_score(1_000_000.0).expect("handle score");
        assert_ne!(g.ante_current, ante_before);
        assert!(Tag::iter().any(|t| t == g.small_blind_tag));
        assert!(Tag::iter().any(|t| t == g.big_blind_tag));
    }

    #[test]
    fn test_current_boss_set_on_game_new() {
        let g = Game::new(Config::default());
        assert!(g.current_boss.is_some());
        assert!(!g.current_boss.unwrap().is_finisher());
    }

    #[test]
    fn test_current_boss_redrawn_after_boss_defeated() {
        let mut g = Game {
            stage: Stage::Blind(Blind::Boss),
            blind: Some(Blind::Boss),
            ..Default::default()
        };
        g.handle_score(1_000_000.0).expect("handle score");
        let boss = g
            .current_boss
            .expect("current_boss redrawn after ante advance");
        assert_eq!(boss.is_finisher(), g.ante_current.as_i32() % 8 == 0);
    }

    #[test]
    fn test_skip_blind_banks_the_predrawn_tag() {
        let mut g = Game::default();
        g.start();
        let expected = g.small_blind_tag;
        g.skip_blind(Blind::Small).expect("skip small blind");
        assert_eq!(g.tags, vec![TagInstance::new(expected)]);
    }

    #[test]
    fn test_cashout_drains_and_applies_tags() {
        let mut g = Game {
            stage: Stage::PostBlind(),
            ..Default::default()
        };
        g.tags = vec![Tag::Handy.into(), Tag::Garbage.into()];
        g.cashout().expect("cashout");
        assert!(g.tags.is_empty());
    }

    #[test]
    fn test_finish_pack_does_not_touch_tags() {
        let mut g = Game::default();
        g.start();
        g.tags = vec![Tag::Handy.into()];
        g.open_pack = Some(OpenPackState {
            picks_remaining: 1,
            description: String::new(),
            contents: vec![],
        });
        g.stage = Stage::PackOpen();
        g.skip_pack().expect("skip pack");
        assert_eq!(g.tags, vec![Tag::Handy.into()]);
    }

    #[test]
    fn test_pick_pack_card_planet() {
        use crate::planet::Planets;
        let mut g = Game::default();
        g.start();
        g.open_pack = Some(OpenPackState {
            picks_remaining: 1,
            description: String::new(),
            contents: vec![PackContent::Planet(Planets::Mercury)],
        });
        g.stage = Stage::PackOpen();
        let level_before = g.planetarium.level(HandRank::OnePair).level;
        g.pick_pack_card(PackContent::Planet(Planets::Mercury))
            .expect("pick planet");
        assert_eq!(g.stage, Stage::Shop());
        assert!(g.open_pack.is_none());
        assert_eq!(
            g.planetarium.level(HandRank::OnePair).level,
            level_before + 1
        );
    }

    #[test]
    fn test_pick_pack_card_joker() {
        use crate::joker::Jokers;
        use balatro_types::joker::TheJoker;
        let mut g = Game::default();
        g.start();
        let joker = Jokers::TheJoker(TheJoker::default());
        let before_len = g.jokers.len();
        g.open_pack = Some(OpenPackState {
            picks_remaining: 1,
            description: String::new(),
            contents: vec![PackContent::Joker(joker.clone())],
        });
        g.stage = Stage::PackOpen();
        g.pick_pack_card(PackContent::Joker(joker))
            .expect("pick joker");
        assert_eq!(g.jokers.len(), before_len + 1);
        assert_eq!(g.stage, Stage::Shop());
        assert!(g.open_pack.is_none());
    }

    #[test]
    fn test_pick_pack_card_joker_slots_full() {
        use crate::joker::Jokers;
        use balatro_types::joker::TheJoker;
        let mut g = Game::default();
        g.start();
        let slots = g.config.joker_slots;
        for _ in 0..slots {
            g.jokers.push(Jokers::TheJoker(TheJoker::default()));
        }
        let joker = Jokers::TheJoker(TheJoker::default());
        g.open_pack = Some(OpenPackState {
            picks_remaining: 1,
            description: String::new(),
            contents: vec![PackContent::Joker(joker.clone())],
        });
        g.stage = Stage::PackOpen();
        let res = g.pick_pack_card(PackContent::Joker(joker));
        assert!(matches!(res, Err(GameError::NoAvailableSlot)));
    }

    #[test]
    fn test_negative_joker_from_pack_expands_slots() {
        use crate::joker::Jokers;
        use balatro_types::joker::TheJoker;
        let mut g = Game::default();
        g.start();
        let slots = g.config.joker_slots;
        for _ in 0..slots {
            g.jokers.push(Jokers::TheJoker(TheJoker::default()));
        }
        let mut neg_joker = Jokers::TheJoker(TheJoker::default());
        neg_joker.set_edition(Edition::Negative);
        g.open_pack = Some(OpenPackState {
            picks_remaining: 1,
            description: String::new(),
            contents: vec![PackContent::Joker(neg_joker.clone())],
        });
        g.stage = Stage::PackOpen();
        g.pick_pack_card(PackContent::Joker(neg_joker))
            .expect("pick negative joker from full pack");
        assert_eq!(g.config.joker_slots, slots + 1);
        assert_eq!(g.jokers.len(), slots + 1);
        assert_eq!(g.stage, Stage::Shop());
        assert!(g.open_pack.is_none());
    }

    #[test]
    fn test_pick_pack_card_targeting_tarot() {
        let mut g = Game::default();
        g.start();
        assert!(Tarot::Lovers.requires_targets());
        g.open_pack = Some(OpenPackState {
            picks_remaining: 1,
            description: String::new(),
            contents: vec![PackContent::Tarot(Tarot::Lovers)],
        });
        g.stage = Stage::PackOpen();
        g.pick_pack_card(PackContent::Tarot(Tarot::Lovers))
            .expect("pick targeting tarot");
        assert!(matches!(g.stage, Stage::TarotHand(Tarot::Lovers)));
        assert_eq!(g.tarot_prev_stage, Some(Stage::PackOpen()));
        // picks_remaining decremented later in apply_tarot, not here
        assert_eq!(g.open_pack.as_ref().unwrap().picks_remaining, 1);
    }

    #[test]
    fn test_pick_pack_card_targeting_spectral() {
        use crate::spectral::Spectral;
        let mut g = Game::default();
        g.start();
        assert!(Spectral::Talisman.requires_targets());
        g.open_pack = Some(OpenPackState {
            picks_remaining: 1,
            description: String::new(),
            contents: vec![PackContent::Spectral(Spectral::Talisman)],
        });
        g.stage = Stage::PackOpen();
        g.pick_pack_card(PackContent::Spectral(Spectral::Talisman))
            .expect("pick targeting spectral");
        assert!(matches!(g.stage, Stage::SpectralHand(Spectral::Talisman)));
        assert_eq!(g.spectral_prev_stage, Some(Stage::PackOpen()));
        // picks_remaining decremented later in apply_spectral, not here
        assert_eq!(g.open_pack.as_ref().unwrap().picks_remaining, 1);
    }

    #[test]
    fn test_pick_pack_card_spectral_immediate_apply() {
        use crate::spectral::Spectral;
        let mut g = Game::default();
        g.start();
        assert!(!Spectral::Sigil.requires_targets());
        g.available.extend(vec![crate::card::Card::new(
            crate::card::Value::Two,
            crate::card::Suit::Heart,
        )]);
        g.open_pack = Some(OpenPackState {
            picks_remaining: 1,
            description: String::new(),
            contents: vec![PackContent::Spectral(Spectral::Sigil)],
        });
        g.stage = Stage::PackOpen();
        g.pick_pack_card(PackContent::Spectral(Spectral::Sigil))
            .expect("pick immediate-apply spectral");
        assert_eq!(g.stage, Stage::Shop());
        assert!(g.open_pack.is_none());
    }

    #[test]
    fn test_reroll_invalid_outside_shop() {
        let mut g = Game::default();
        g.start();
        g.stage = Stage::Blind(Blind::Small);
        let res = g.reroll();
        assert!(matches!(res, Err(GameError::InvalidStage)));
    }

    #[test]
    fn test_reroll_insufficient_balance() {
        let mut g = Game::default();
        g.start();
        g.stage = Stage::Shop();
        g.money = 0;
        let res = g.reroll();
        assert!(matches!(res, Err(GameError::InvalidBalance)));
    }

    #[test]
    fn test_reroll_deducts_cost() {
        let mut g = Game::default();
        g.start();
        g.stage = Stage::Shop();
        g.money = 10;
        g.reroll().expect("reroll");
        assert_eq!(g.money, 5);
    }

    #[test]
    fn test_reroll_increments_cost() {
        let mut g = Game::default();
        g.start();
        g.stage = Stage::Shop();
        g.money = 20;
        g.reroll().expect("first reroll");
        assert_eq!(g.reroll_cost, 6);
        g.reroll().expect("second reroll");
        assert_eq!(g.reroll_cost, 7);
        assert_eq!(g.money, 9); // 20 - 5 - 6
    }

    #[test]
    fn test_reroll_regenerates_shop_cards() {
        let mut g = Game::default();
        g.start();
        g.stage = Stage::Shop();
        g.money = 10;
        let old_joker = crate::joker::jokers_by_rarity(crate::joker::Rarity::Common)[0].clone();
        g.shop.jokers = vec![old_joker.clone().into()];
        g.shop.consumables = Vec::new();
        g.reroll().expect("reroll");
        assert_eq!(g.shop.jokers.len() + g.shop.consumables.len(), 2);
        let still_present = g
            .shop
            .jokers
            .iter()
            .any(|j| std::mem::discriminant(&j.item) == std::mem::discriminant(&old_joker));
        assert!(!still_present);
    }

    // --- vouchers ---

    /// A game sitting in a freshly-stocked shop, having cashed out (so the
    /// ante's voucher offer has been drawn), with `money` to spend.
    fn game_in_shop(money: usize) -> Game {
        let mut g = Game::default();
        g.start();
        g.stage = Stage::PostBlind();
        g.handle_action(Action::CashOut(0)).expect("cash out");
        g.money = money;
        g
    }

    fn redeem(g: &mut Game, voucher: Voucher) {
        g.shop.vouchers = vec![voucher.into()];
        g.money = g.money.max(voucher.cost());
        g.handle_action(Action::BuyVoucher(voucher))
            .expect("buy voucher");
    }

    #[test]
    fn test_shop_offers_a_voucher_after_cashout() {
        let g = game_in_shop(0);
        let offered = g
            .shop
            .vouchers
            .first()
            .map(|offer| offer.item)
            .expect("ante 1 offers a voucher");
        // Only tier-1 vouchers can show up before anything is redeemed.
        assert_eq!(offered.requires(), None);
    }

    #[test]
    fn test_voucher_offer_survives_reroll_but_not_purchase() {
        let mut g = game_in_shop(50);
        let offered = g
            .shop
            .vouchers
            .first()
            .map(|offer| offer.item)
            .expect("voucher offered");

        g.reroll().expect("reroll");
        assert_eq!(
            g.shop.vouchers.first().map(|offer| offer.item),
            Some(offered),
            "reroll must not touch it"
        );

        g.handle_action(Action::BuyVoucher(offered))
            .expect("buy voucher");
        assert!(g.shop.vouchers.is_empty());
        assert!(g.vouchers.has(offered));
        assert_eq!(g.money, 50 - 5 - offered.cost(), "reroll then voucher");
    }

    #[test]
    fn test_voucher_offer_stays_gone_for_the_rest_of_the_ante() {
        let mut g = game_in_shop(50);
        let offered = g
            .shop
            .vouchers
            .first()
            .map(|offer| offer.item)
            .expect("voucher offered");
        g.handle_action(Action::BuyVoucher(offered))
            .expect("buy voucher");

        // Next round, same ante: no new offer.
        g.handle_action(Action::NextRound()).expect("next round");
        g.stage = Stage::PostBlind();
        g.handle_action(Action::CashOut(0)).expect("cash out");
        assert!(g.shop.vouchers.is_empty());

        // New ante: a fresh offer, and never the one already redeemed.
        g.ante_current = Ante::Two;
        g.stage = Stage::PostBlind();
        g.handle_action(Action::CashOut(0)).expect("cash out");
        let next = g
            .shop
            .vouchers
            .first()
            .map(|offer| offer.item)
            .expect("ante 2 offers a voucher");
        assert_ne!(next, offered);
    }

    #[test]
    fn test_cannot_buy_voucher_twice_or_without_funds() {
        let mut g = game_in_shop(0);
        let offered = g
            .shop
            .vouchers
            .first()
            .map(|offer| offer.item)
            .expect("voucher offered");
        assert!(matches!(
            g.handle_action(Action::BuyVoucher(offered)),
            Err(GameError::InvalidBalance)
        ));

        redeem(&mut g, offered);
        g.shop.vouchers = vec![offered.into()];
        g.money = 100;
        assert!(matches!(
            g.handle_action(Action::BuyVoucher(offered)),
            Err(GameError::VoucherAlreadyRedeemed)
        ));
    }

    #[test]
    fn test_upgrade_voucher_only_offered_once_base_is_owned() {
        let mut g = game_in_shop(100);
        // Fast mode draws from the offerable pool, so with only the
        // upgrade's base missing it can never surface the upgrade.
        for _ in 0..50 {
            g.voucher_ante = None;
            g.ante_current = Ante::One;
            g.refresh_voucher_offer();
            let offered = g
                .shop
                .vouchers
                .first()
                .map(|offer| offer.item)
                .expect("voucher offered");
            assert_eq!(offered.requires(), None, "upgrade offered with no base");
        }

        redeem(&mut g, Voucher::Overstock);
        assert!(g.vouchers.is_offerable(Voucher::OverstockPlus));
    }

    #[test]
    fn test_overstock_widens_the_shop() {
        let mut g = game_in_shop(100);
        let before = g.shop.jokers.len() + g.shop.consumables.len() + g.shop.cards.len();
        assert_eq!(before, 2);

        redeem(&mut g, Voucher::Overstock);
        // Applied to the shop the player is standing in, not just the next.
        let after = g.shop.jokers.len() + g.shop.consumables.len() + g.shop.cards.len();
        assert_eq!(after, 3);

        // ...and to every later refresh.
        g.reroll().expect("reroll");
        assert_eq!(
            g.shop.jokers.len() + g.shop.consumables.len() + g.shop.cards.len(),
            3
        );
    }

    #[test]
    fn test_clearance_sale_discounts_cards_and_packs_but_not_vouchers() {
        let mut g = game_in_shop(100);
        redeem(&mut g, Voucher::ClearanceSale);

        let joker = crate::joker::jokers_by_rarity(crate::joker::Rarity::Common)[0].clone();
        g.shop.jokers = vec![joker.clone().into()];
        g.jokers.clear();
        let full = joker.cost();
        let money_before = g.money;
        g.buy_joker(joker).expect("buy joker");
        assert_eq!(g.money, money_before - (full * 3 / 4));

        // Vouchers keep their sticker price.
        g.shop.vouchers = vec![Voucher::Blank.into()];
        let money_before = g.money;
        g.handle_action(Action::BuyVoucher(Voucher::Blank))
            .expect("buy voucher");
        assert_eq!(g.money, money_before - Voucher::Blank.cost());
    }

    #[test]
    fn test_reroll_vouchers_cut_the_price_immediately() {
        let mut g = game_in_shop(100);
        assert_eq!(g.reroll_cost, 5);
        redeem(&mut g, Voucher::RerollSurplus);
        assert_eq!(g.reroll_cost, 3, "current shop gets the discount too");
        assert_eq!(g.base_reroll_cost(), 3);

        redeem(&mut g, Voucher::RerollGlut);
        assert_eq!(g.reroll_cost, 1);
    }

    #[test]
    fn test_slot_and_resource_vouchers() {
        let mut g = game_in_shop(100);
        let slots = g.consumable_slots();
        redeem(&mut g, Voucher::CrystalBall);
        assert_eq!(g.consumable_slots(), slots + 1);

        let joker_slots = g.joker_slots();
        redeem(&mut g, Voucher::Antimatter);
        assert_eq!(g.joker_slots(), joker_slots + 1);

        let hand_size = g.hand_size();
        redeem(&mut g, Voucher::PaintBrush);
        assert_eq!(g.hand_size(), hand_size + 1);

        // Per-round resources take effect at the start of the next round.
        redeem(&mut g, Voucher::Grabber);
        redeem(&mut g, Voucher::Wasteful);
        assert_eq!(g.plays_per_round(), g.config.plays + 1);
        assert_eq!(g.discards_per_round(), g.config.discards + 1);
        g.clear_blind();
        assert_eq!(g.plays, g.config.plays + 1);
        assert_eq!(g.discards(), g.config.discards + 1);
    }

    // Regression: `clear_blind` resets the per-round counters when a blind
    // is *finished*, which happens before the shop opens. A voucher bought
    // in that shop was landing on an already-set counter and appeared to do
    // nothing until the round after next.
    #[test]
    fn test_hand_vouchers_apply_to_the_very_next_blind() {
        let mut g = game_in_shop(100);
        let base_plays = g.config.plays;
        let base_discards = g.config.discards;

        redeem(&mut g, Voucher::Grabber);
        redeem(&mut g, Voucher::Wasteful);

        g.handle_action(Action::NextRound()).expect("next round");
        g.handle_action(Action::SelectBlind(Blind::Small))
            .expect("select blind");

        assert_eq!(g.plays, base_plays + 1, "Grabber must count this round");
        assert_eq!(
            g.discards(),
            base_discards + 1,
            "Wasteful must count this round"
        );
    }

    // Same path, but for the vouchers that *cost* a resource.
    #[test]
    fn test_hieroglyph_costs_a_hand_on_the_very_next_blind() {
        let mut g = game_in_shop(100);
        let base_plays = g.config.plays;
        g.ante_current = Ante::Three;

        redeem(&mut g, Voucher::Hieroglyph);
        g.handle_action(Action::NextRound()).expect("next round");
        g.handle_action(Action::SelectBlind(Blind::Small))
            .expect("select blind");

        assert_eq!(g.plays, base_plays - 1);
        assert_eq!(g.ante_current, Ante::Two);
    }

    #[test]
    fn test_paint_brush_deals_a_bigger_hand_on_the_very_next_blind() {
        let mut g = game_in_shop(100);
        let base_hand = g.config.available;

        redeem(&mut g, Voucher::PaintBrush);
        g.handle_action(Action::NextRound()).expect("next round");
        g.handle_action(Action::SelectBlind(Blind::Small))
            .expect("select blind");

        assert_eq!(g.available.cards().len(), base_hand + 1);
    }

    #[test]
    fn test_hieroglyph_lowers_the_ante_and_costs_a_hand() {
        let mut g = game_in_shop(100);
        g.ante_current = Ante::Three;
        let hands = g.plays_per_round();

        redeem(&mut g, Voucher::Hieroglyph);
        assert_eq!(g.ante_current, Ante::Two);
        assert_eq!(g.plays_per_round(), hands - 1);
        assert_eq!(g.discards_per_round(), g.config.discards);
    }

    #[test]
    fn test_seed_money_raises_the_interest_cap() {
        let mut g = game_in_shop(100);
        assert_eq!(g.interest_max(), g.config.interest_max);
        redeem(&mut g, Voucher::SeedMoney);
        assert_eq!(g.interest_max(), g.config.interest_max + 5);
        redeem(&mut g, Voucher::MoneyTree);
        assert_eq!(g.interest_max(), g.config.interest_max + 15);
    }

    #[test]
    fn test_observatory_multiplies_mult_for_held_planets() {
        use crate::planet::Planets;

        // Two Kings = OnePair: 10 chips + 10 per King, 2 mult -> 30 * 2 = 60.
        let cards = vec![
            Card::new(Value::King, Suit::Heart),
            Card::new(Value::King, Suit::Spade),
        ];
        let hand = SelectHand::new(cards).best_hand().unwrap();

        let mut g = Game::default();
        assert_eq!(g.calc_score(hand.clone()), 60.0);

        // Mercury is OnePair's planet, so Observatory applies: mult 2 -> 3.
        g.consumables.push(Consumable::Planet(Planets::Mercury));
        g.vouchers.redeem(Voucher::Observatory);
        assert_eq!(g.calc_score(hand.clone()), 90.0);

        // A planet for a different hand does nothing.
        g.consumables = vec![Consumable::Planet(Planets::Jupiter)];
        assert_eq!(g.calc_score(hand), 60.0);
    }

    #[test]
    fn test_telescope_puts_the_most_played_planet_in_celestial_packs() {
        use crate::pack::{PackCategory, PackContent};
        use crate::planet::Planets;

        let mut g = game_in_shop(100);
        // Make Flush the most played hand, then take Telescope.
        for _ in 0..5 {
            g.planetarium.play(HandRank::Flush);
        }
        redeem(&mut g, Voucher::Telescope);
        assert_eq!(g.most_played_hand_rank(), HandRank::Flush);

        let mut saw_celestial = false;
        for _ in 0..200 {
            g.stage = Stage::PostBlind();
            g.handle_action(Action::CashOut(0)).expect("cash out");
            for pack in &g.shop.packs {
                if pack.category != PackCategory::Celestial {
                    continue;
                }
                saw_celestial = true;
                assert!(
                    pack.contents
                        .contains(&PackContent::Planet(Planets::Jupiter)),
                    "Celestial pack without the most played hand's planet: {:?}",
                    pack.contents
                );
            }
        }
        assert!(saw_celestial, "no Celestial pack generated in 200 shops");
    }

    #[test]
    fn test_magic_trick_puts_buyable_playing_cards_in_the_shop() {
        let mut g = game_in_shop(100);
        redeem(&mut g, Voucher::MagicTrick);

        // Playing cards are one of four outcomes per slot; reroll until seen.
        let mut card = None;
        for _ in 0..500 {
            if let Some(c) = g.shop.cards.first().map(|offer| offer.item) {
                card = Some(c);
                break;
            }
            g.money = 100;
            g.reroll().expect("reroll");
        }
        let card = card.expect("Magic Trick never produced a shop playing card");
        // Without Illusion, shop cards are plain.
        assert!(card.enhancement.is_none() && card.seal.is_none());
        assert_eq!(card.edition, Edition::Base);

        let deck_before = g.deck.len();
        g.money = 100;
        g.handle_action(Action::BuyPlayingCard(card))
            .expect("buy playing card");
        assert_eq!(g.deck.len(), deck_before + 1);
        assert!(g.deck.cards().iter().any(|c| c.id == card.id));
        assert!(!g.shop.cards.iter().any(|c| c.id == card.id));
        assert_eq!(g.money, 100 - card.shop_cost());
    }

    // regression: `buy_playing_card` didn't check `deck_max` itself
    #[test]
    fn test_buy_playing_card_rejects_a_full_deck() {
        let mut g = game_in_shop(100);
        redeem(&mut g, Voucher::MagicTrick);

        let mut card = None;
        for _ in 0..500 {
            if let Some(c) = g.shop.cards.first().map(|offer| offer.item) {
                card = Some(c);
                break;
            }
            g.money = 100;
            g.reroll().expect("reroll");
        }
        let card = card.expect("Magic Trick never produced a shop playing card");

        // Cap the deck at its current size so there's no room left.
        g.config.deck_max = g.deck.len() + g.available.cards().len() + g.discarded.len();
        g.money = 100;
        assert!(matches!(
            g.handle_action(Action::BuyPlayingCard(card)),
            Err(GameError::NoAvailableSlot)
        ));
    }

    #[test]
    fn test_buy_voucher_round_trips_through_the_action_space() {
        let mut g = game_in_shop(100);
        let offered = g
            .shop
            .vouchers
            .first()
            .map(|offer| offer.item)
            .expect("voucher offered");
        let space = g.gen_action_space();
        let index = space
            .to_vec()
            .iter()
            .enumerate()
            .find_map(|(i, _)| match space.to_action(i, &g) {
                Ok(Action::BuyVoucher(v)) if v == offered => Some(i),
                _ => None,
            })
            .expect("BuyVoucher is unmasked in the shop");
        g.handle_action_index(index).expect("handle action index");
        assert!(g.vouchers.has(offered));
    }

    #[test]
    fn test_vouchers_survive_a_save_load_round_trip() {
        let mut g = game_in_shop(100);
        redeem(&mut g, Voucher::CrystalBall);
        redeem(&mut g, Voucher::Grabber);
        let slots = g.consumable_slots();
        let plays = g.plays_per_round();

        let json = g.to_json().expect("serialize");
        let loaded = Game::from_json(&json).expect("deserialize");
        assert_eq!(loaded.vouchers.owned(), g.vouchers.owned());
        // Derived, not baked into Config — so no double application.
        assert_eq!(loaded.consumable_slots(), slots);
        assert_eq!(loaded.plays_per_round(), plays);
    }

    fn single_card_game(card: Card) -> Game {
        let mut game = Game::default();
        game.available = Available::from_cards(vec![(card, false)]);
        game
    }

    #[test]
    fn test_calc_score_pure_is_deterministic_and_pure() {
        let card = Card::new(Value::Ace, Suit::Heart);
        let game = single_card_game(card);

        let before_money = game.money;
        let before_plays = game.planetarium.level(HandRank::HighCard).plays;

        let evaluation = game.calc_score_pure(&[card]).expect("legal play");

        assert_eq!(evaluation.triggers, 0);
        assert!(evaluation.exact);
        assert_eq!(evaluation.score, 16.0);
        assert_eq!(evaluation.money_delta, 0.0);
        // The input game must not have been mutated.
        assert_eq!(game.money, before_money);
        assert_eq!(
            game.planetarium.level(HandRank::HighCard).plays,
            before_plays
        );
    }

    #[test]
    fn test_calc_score_pure_summary_matches_full_evaluation() {
        let mut card = Card::new(Value::Ace, Suit::Heart);
        card.enhancement = Some(Enhancement::Lucky);
        let game = single_card_game(card);
        let made = SelectHand::new(vec![card])
            .best_hand_with_rules(game.hand_rules())
            .expect("made hand");

        let full = game.calc_score_pure(&[card]).expect("full");
        let summary = game.calc_score_pure_summary(&[card]).expect("summary");
        let made_full = game
            .calc_score_pure_made(&[card], made.clone())
            .expect("made full");
        let made_summary = game
            .calc_score_pure_made_summary(&[card], made)
            .expect("made summary");

        assert_eq!(made_full.score.to_bits(), full.score.to_bits());
        assert_eq!(made_full.money_delta.to_bits(), full.money_delta.to_bits());
        assert_eq!(made_full.min_score, full.min_score);
        assert_eq!(made_full.max_score, full.max_score);
        assert_eq!(made_full.triggers, full.triggers);

        for evaluation in [&summary, &made_summary] {
            // Ranking summary may differ by the final score floor, but bounds
            // and money remain exact.
            assert!((evaluation.score - full.score).abs() < 1.0);
            assert!((evaluation.money_delta - full.money_delta).abs() < 1e-9);
            assert_eq!(evaluation.min_score, full.min_score);
            assert_eq!(evaluation.max_score, full.max_score);
            assert_eq!(evaluation.triggers, full.triggers);
            assert_eq!(evaluation.exact, full.exact);
        }
        assert_eq!(full.jokers_after.len(), game.jokers.len());
        assert!(summary.jokers_after.is_empty());
        assert!(made_summary.jokers_after.is_empty());
    }

    fn pure_game(hand: Vec<Card>, jokers: Vec<Jokers>) -> Game {
        let mut game = Game::default();
        game.stage = Stage::Blind(Blind::Small);
        game.blind = Some(Blind::Small);
        game.available = Available::from_cards(hand.iter().map(|card| (*card, false)).collect());
        for (index, joker) in jokers.into_iter().enumerate() {
            let mut joker = joker;
            joker.set_instance_id(index + 1);
            game.jokers.push(joker);
        }
        game.register_jokers();
        game
    }

    /// A pure game already inside Crimson Heart's Boss Blind. The debuff is
    /// only meaningful while this boss is active, so tests that exercise it
    /// must use this helper rather than `pure_game`.
    fn crimson_heart_game(hand: Vec<Card>, jokers: Vec<Jokers>) -> Game {
        let mut game = pure_game(hand, jokers);
        game.stage = Stage::Blind(Blind::Boss);
        game.blind = Some(Blind::Boss);
        game.current_boss = Some(BossBlind::CrimsonHeart);
        game.register_jokers();
        game
    }

    fn lucky(value: Value, suit: Suit) -> Card {
        let mut card = Card::new(value, suit);
        card.enhancement = Some(Enhancement::Lucky);
        card
    }

    fn assert_fast_matches_exact(game: &Game, played: &[Card], label: &str) {
        let mut fast = game.clone();
        fast.fast_prob_scoring = true;
        let mut exact = game.clone();
        exact.fast_prob_scoring = false;

        let fast_eval = fast
            .calc_score_pure_summary(played)
            .expect("fast evaluation");
        let exact_eval = exact.calc_score_pure(played).expect("exact evaluation");

        eprintln!(
            "{label}: fast score={} money={} triggers={} min={} max={} | exact score={} money={} triggers={} min={} max={}",
            fast_eval.score,
            fast_eval.money_delta,
            fast_eval.triggers,
            fast_eval.min_score,
            fast_eval.max_score,
            exact_eval.score,
            exact_eval.money_delta,
            exact_eval.triggers,
            exact_eval.min_score,
            exact_eval.max_score
        );
        // The final client score is floored after the last multiplier, so a
        // one-pass expected score can differ from the average of the floored
        // outcomes by less than one point. Min/max and money stay exact.
        assert!(
            (fast_eval.score - exact_eval.score).abs() < 1.0,
            "{label}: score {} vs {}",
            fast_eval.score,
            exact_eval.score
        );
        assert!(
            (fast_eval.money_delta - exact_eval.money_delta).abs() < 1e-9,
            "money {} vs {}",
            fast_eval.money_delta,
            exact_eval.money_delta
        );
        assert_eq!(fast_eval.min_score, exact_eval.min_score);
        assert_eq!(fast_eval.max_score, exact_eval.max_score);
        assert_eq!(fast_eval.triggers, exact_eval.triggers);
        assert_eq!(fast_eval.exact, exact_eval.exact);
    }

    fn expected_path_is_some(game: &Game, played: &[Card]) -> bool {
        let made = SelectHand::new(played.to_vec())
            .best_hand_with_rules(game.hand_rules())
            .expect("made hand");
        game.calc_score_pure_expected(played, &made, false)
            .is_some()
    }

    #[test]
    fn expected_scoring_matches_exact_for_independent_probabilities() {
        // Two Lucky face cards, retriggered by Sock and Buskin.
        let hand = vec![
            lucky(Value::King, Suit::Heart),
            lucky(Value::King, Suit::Diamond),
            Card::new(Value::Queen, Suit::Club),
            Card::new(Value::Nine, Suit::Diamond),
            Card::new(Value::Four, Suit::Spade),
        ];
        let game = pure_game(
            hand.clone(),
            vec![Jokers::SockAndBuskin(SockAndBuskin::default())],
        );
        assert_fast_matches_exact(&game, &hand[..2], "lucky_sock");
        assert!(expected_path_is_some(&game, &hand[..2]));

        // Bloodstone (multiplicative) plus Misprint (uniform range) on a flush.
        let hand = vec![
            Card::new(Value::Ace, Suit::Heart),
            Card::new(Value::King, Suit::Heart),
            Card::new(Value::Queen, Suit::Heart),
            Card::new(Value::Jack, Suit::Heart),
            Card::new(Value::Nine, Suit::Heart),
        ];
        let game = pure_game(
            hand.clone(),
            vec![
                Jokers::Bloodstone(Bloodstone::default()),
                Jokers::Misprint(Misprint::default()),
            ],
        );
        let bloodstone = pure_game(
            hand.clone(),
            vec![Jokers::Bloodstone(Bloodstone::default())],
        );
        assert_fast_matches_exact(&bloodstone, &hand, "bloodstone_only");
        assert!(expected_path_is_some(&bloodstone, &hand));

        let misprint = pure_game(hand.clone(), vec![Jokers::Misprint(Misprint::default())]);
        assert_fast_matches_exact(&misprint, &hand, "misprint_only");
        assert!(expected_path_is_some(&misprint, &hand));

        assert_fast_matches_exact(&game, &hand, "bloodstone_misprint");
        assert!(expected_path_is_some(&game, &hand));

        // Business Card money and Reserved Parking held-face money.
        let hand = vec![
            Card::new(Value::King, Suit::Spade),
            Card::new(Value::Queen, Suit::Spade),
            Card::new(Value::Jack, Suit::Spade),
            Card::new(Value::Ten, Suit::Spade),
            Card::new(Value::Nine, Suit::Spade),
            Card::new(Value::Ace, Suit::Heart),
            Card::new(Value::King, Suit::Heart),
        ];
        let game = pure_game(
            hand.clone(),
            vec![
                Jokers::BusinessCard(BusinessCard::default()),
                Jokers::ReservedParking(ReservedParking::default()),
            ],
        );
        assert_fast_matches_exact(&game, &hand[..5], "business_reserved");
        assert!(expected_path_is_some(&game, &hand[..5]));

        // Lucky mult/money, Bloodstone, and Misprint together.
        let hand = vec![
            lucky(Value::King, Suit::Heart),
            lucky(Value::King, Suit::Diamond),
            Card::new(Value::Queen, Suit::Heart),
            Card::new(Value::Nine, Suit::Heart),
            Card::new(Value::Four, Suit::Heart),
        ];
        let game = pure_game(
            hand.clone(),
            vec![
                Jokers::Bloodstone(Bloodstone::default()),
                Jokers::Misprint(Misprint::default()),
            ],
        );
        assert_fast_matches_exact(&game, &hand[..2], "lucky_bloodstone_misprint");
        assert!(expected_path_is_some(&game, &hand[..2]));
    }

    #[test]
    fn full_evaluation_stays_exact_when_fast_scoring_is_enabled() {
        let hand = vec![
            lucky(Value::King, Suit::Heart),
            lucky(Value::King, Suit::Diamond),
            Card::new(Value::Seven, Suit::Club),
        ];
        let game = pure_game(
            hand.clone(),
            vec![Jokers::Bloodstone(Bloodstone::default())],
        );
        let fast = game.calc_score_pure(&hand[..2]).expect("fast flag full");
        let mut exact_game = game.clone();
        exact_game.fast_prob_scoring = false;
        let exact = exact_game.calc_score_pure(&hand[..2]).expect("exact full");
        assert_eq!(fast.score.to_bits(), exact.score.to_bits());
        assert_eq!(fast.money_delta.to_bits(), exact.money_delta.to_bits());
        assert_eq!(fast.min_score, exact.min_score);
        assert_eq!(fast.max_score, exact.max_score);
        assert_eq!(fast.triggers, exact.triggers);
    }

    #[test]
    fn expected_scoring_matches_exact_for_deterministic_hands() {
        let hand = vec![
            Card::new(Value::King, Suit::Heart),
            Card::new(Value::King, Suit::Diamond),
            Card::new(Value::Seven, Suit::Club),
        ];
        let game = pure_game(hand.clone(), vec![Jokers::TheJoker(TheJoker::default())]);
        assert_fast_matches_exact(&game, &hand[..2], "deterministic");
        assert!(expected_path_is_some(&game, &hand[..2]));
    }

    #[test]
    fn expected_scoring_falls_back_for_correlated_effects() {
        // Lucky Cat reacts to Lucky triggers; its x_mult is correlated with the
        // Lucky +20 Mult roll.
        let hand = vec![
            lucky(Value::King, Suit::Heart),
            lucky(Value::King, Suit::Diamond),
            Card::new(Value::Seven, Suit::Club),
        ];
        let game = pure_game(
            hand.clone(),
            vec![
                Jokers::LuckyCat(LuckyCat::default()),
                Jokers::SockAndBuskin(SockAndBuskin::default()),
            ],
        );
        assert!(!expected_path_is_some(&game, &hand[..2]));
        assert_fast_matches_exact(&game, &hand[..2], "fallback");

        // Space Joker upgrades the hand level probabilistically.
        let game = pure_game(
            hand.clone(),
            vec![Jokers::SpaceJoker(SpaceJoker::default())],
        );
        assert!(!expected_path_is_some(&game, &hand[..2]));
        assert_fast_matches_exact(&game, &hand[..2], "fallback");

        // Bull turns probabilistic money into score.
        let face_cards = vec![
            Card::new(Value::King, Suit::Spade),
            Card::new(Value::Queen, Suit::Spade),
            Card::new(Value::Jack, Suit::Spade),
            Card::new(Value::Ten, Suit::Spade),
            Card::new(Value::Nine, Suit::Spade),
        ];
        let game = pure_game(
            face_cards.clone(),
            vec![
                Jokers::BusinessCard(BusinessCard::default()),
                Jokers::Bull(Bull::default()),
            ],
        );
        assert!(!expected_path_is_some(&game, &face_cards));
        assert_fast_matches_exact(&game, &face_cards, "fallback_bull");

        // Bootstraps has the same integer-money interaction.
        let game = pure_game(
            hand.clone(),
            vec![
                Jokers::LuckyCat(LuckyCat::default()),
                Jokers::Bootstraps(Bootstraps::default()),
            ],
        );
        assert!(!expected_path_is_some(&game, &hand[..2]));
        assert_fast_matches_exact(&game, &hand[..2], "fallback");
    }

    #[test]
    fn test_calc_score_pure_lucky_is_expected_value() {
        let mut card = Card::new(Value::Ace, Suit::Heart);
        card.enhancement = Some(Enhancement::Lucky);
        let game = single_card_game(card);

        let evaluation = game.calc_score_pure(&[card]).expect("legal play");

        assert_eq!(evaluation.triggers, 2);
        assert!(evaluation.exact);
        // High card: (5 + 11) chips, (1 + 0.2 * 20) mult.
        assert!((evaluation.score - 80.0).abs() < 1e-9);
        // 1 in 15 chance of $20.
        assert!((evaluation.money_delta - 20.0 / 15.0).abs() < 1e-9);
        assert_eq!(evaluation.min_score, 16.0);
        assert_eq!(evaluation.max_score, 16.0 * 21.0);
    }

    #[test]
    fn test_calc_score_pure_mixed_range_and_trigger_spans_the_range() {
        let mut card = Card::new(Value::Ace, Suit::Heart);
        card.enhancement = Some(Enhancement::Lucky);
        let mut game = single_card_game(card);
        game.jokers = vec![Jokers::Misprint(crate::joker::Misprint::default())];
        game.effect_registry
            .register_jokers(game.jokers.clone(), &game.clone());

        let evaluation = game.calc_score_pure(&[card]).expect("legal play");

        // Lucky's two rolls plus Misprint's uniform mult range.
        assert_eq!(evaluation.triggers, 3);
        assert!(evaluation.exact);
        // High card 16 chips, 1 Mult, plus Lucky's +20 and Misprint's 0..23.
        assert_eq!(evaluation.min_score, 16.0);
        assert!(evaluation.max_score >= 16.0 * (1.0 + 20.0 + 23.0));
        assert!(evaluation.score > evaluation.min_score);
        assert!(evaluation.score < evaluation.max_score);
    }

    #[test]
    fn test_calc_score_pure_business_card_money() {
        let mut game = Game::default();
        let joker = Jokers::BusinessCard(crate::joker::BusinessCard::default());
        game.jokers = vec![joker];
        game.effect_registry
            .register_jokers(game.jokers.clone(), &game.clone());

        let card = Card::new(Value::King, Suit::Heart);
        game.available = Available::from_cards(vec![(card, false)]);

        let evaluation = game.calc_score_pure(&[card]).expect("legal play");

        assert_eq!(evaluation.triggers, 1);
        assert!(evaluation.exact);
        assert!((evaluation.money_delta - 1.0).abs() < 1e-9);
        assert!((evaluation.score - 15.0).abs() < 1e-9);
    }

    #[test]
    fn test_glass_x1_5_preserves_fractional_mult() {
        let mut card = Card::new(Value::King, Suit::Club);
        card.enhancement = Some(Enhancement::Glass);
        let mut game = single_card_game(card);
        game.glass_x_mult = 1.5;

        let evaluation = game.calc_score_pure(&[card]).expect("legal play");

        // (5 + 10) chips * 1.5 mult = 22.5, floored to 22.
        assert_eq!(evaluation.score, 22.0);
    }

    #[test]
    fn test_glass_x2_is_integer_mult() {
        let mut card = Card::new(Value::King, Suit::Club);
        card.enhancement = Some(Enhancement::Glass);
        let game = single_card_game(card);

        let evaluation = game.calc_score_pure(&[card]).expect("legal play");

        assert_eq!(evaluation.score, 30.0);
    }

    #[test]
    fn test_polychrome_x1_5_on_one_mult() {
        let mut card = Card::new(Value::Ace, Suit::Heart);
        card.edition = Edition::Polychrome;
        let game = single_card_game(card);

        let evaluation = game.calc_score_pure(&[card]).expect("legal play");

        // (5 + 11) chips * 1.5 mult = 24.
        assert_eq!(evaluation.score, 24.0);
    }

    #[test]
    fn test_glass_and_polychrome_stack_fractionally() {
        let mut card = Card::new(Value::Ace, Suit::Heart);
        card.enhancement = Some(Enhancement::Glass);
        card.edition = Edition::Polychrome;
        let mut game = single_card_game(card);
        game.glass_x_mult = 1.5;

        let evaluation = game.calc_score_pure(&[card]).expect("legal play");

        // (5 + 11) chips * 1.5 * 1.5 = 36.
        assert_eq!(evaluation.score, 36.0);
    }

    #[test]
    fn test_debuffed_joker_does_not_score() {
        let king = Card::new(Value::King, Suit::Heart);
        let game = crimson_heart_game(vec![king], vec![Jokers::TheJoker(TheJoker::default())]);
        let normal = game.calc_score_pure(&[king]).expect("legal play");

        let mut debuffed = game.clone();
        debuffed.set_debuffed_jokers([game.jokers[0].instance_id()].into_iter().collect());
        let score = debuffed.calc_score_pure(&[king]).expect("legal play");

        // High Card: (5 + 10) chips * (1 + 4) mult.
        assert_eq!(normal.score, 75.0);
        // The Joker is disabled, so only the base hand remains.
        assert_eq!(score.score, 15.0);
    }

    #[test]
    fn test_debuffed_copy_target_is_inert() {
        let king = Card::new(Value::King, Suit::Heart);
        // Brainstorm copies the leftmost Joker.
        let game = crimson_heart_game(
            vec![king],
            vec![
                Jokers::TheJoker(TheJoker::default()),
                Jokers::Brainstorm(Brainstorm::default()),
            ],
        );
        let normal = game.calc_score_pure(&[king]).expect("legal play");
        assert_eq!(normal.score, 135.0, "The Joker and its copy both apply");

        let mut debuffed = game.clone();
        debuffed.set_debuffed_jokers([game.jokers[0].instance_id()].into_iter().collect());
        let score = debuffed.calc_score_pure(&[king]).expect("legal play");

        // Copying a disabled Joker produces no effect, and the disabled
        // Joker itself is inert.
        assert_eq!(score.score, 15.0);
    }

    #[test]
    fn test_debuffed_copy_source_is_inert() {
        let king = Card::new(Value::King, Suit::Heart);
        let game = crimson_heart_game(
            vec![king],
            vec![
                Jokers::TheJoker(TheJoker::default()),
                Jokers::Brainstorm(Brainstorm::default()),
            ],
        );
        let normal = game.calc_score_pure(&[king]).expect("legal play");
        assert_eq!(normal.score, 135.0, "Brainstorm copies The Joker");

        // Disable Brainstorm itself; The Joker still applies normally.
        let mut debuffed = game.clone();
        debuffed.set_debuffed_jokers([game.jokers[1].instance_id()].into_iter().collect());
        let score = debuffed.calc_score_pure(&[king]).expect("legal play");

        assert_eq!(score.score, 75.0);
    }

    #[test]
    fn test_debuffed_joker_still_counts_for_swashbuckler() {
        use crate::joker::Swashbuckler;

        let king = Card::new(Value::King, Suit::Heart);
        let game = crimson_heart_game(
            vec![king],
            vec![
                Jokers::TheJoker(TheJoker::default()),
                Jokers::Swashbuckler(Swashbuckler::default()),
            ],
        );
        // The disabled Joker still has a sell value, so Swashbuckler keeps
        // counting it even though its own +4 Mult is gone.
        let sell = game.jokers[0].sell_value();
        let mut debuffed = game.clone();
        debuffed.set_debuffed_jokers([game.jokers[0].instance_id()].into_iter().collect());
        let score = debuffed.calc_score_pure(&[king]).expect("legal play");

        assert_eq!(score.score, 15.0 * (1.0 + sell as f64));
    }

    #[test]
    fn test_debuffed_juggler_does_not_change_hand_size() {
        let game = crimson_heart_game(Vec::new(), vec![Jokers::Juggler(Juggler::default())]);
        let normal = game.joker_hand_delta();

        let mut debuffed = game.clone();
        debuffed.set_debuffed_jokers([game.jokers[0].instance_id()].into_iter().collect());

        assert_eq!(normal, 1);
        assert_eq!(debuffed.joker_hand_delta(), 0);
        assert_eq!(debuffed.jokers.len(), 1, "the slot is still occupied");
    }

    #[test]
    fn test_crimson_heart_reroll_is_deterministic() {
        let king = Card::new(Value::King, Suit::Heart);
        let mut game = crimson_heart_game(
            vec![king],
            vec![
                Jokers::TheJoker(TheJoker::default()),
                Jokers::Juggler(Juggler::default()),
            ],
        );
        game.hands_played_this_round = 1;

        let mut first = game.clone();
        first.reroll_boss_hand_debuff();
        let mut second = game.clone();
        second.reroll_boss_hand_debuff();

        assert_eq!(
            first.debuffed_joker_ids(),
            second.debuffed_joker_ids(),
            "the same hand must pick the same Joker"
        );
        assert_eq!(first.debuffed_joker_ids().len(), 1);
        let chosen = *first.debuffed_joker_ids().iter().next().unwrap();
        assert!(game
            .jokers
            .iter()
            .any(|joker| joker.instance_id() == chosen));
    }

    #[cfg(feature = "serde")]
    #[test]
    fn test_debuffed_jokers_round_trip_through_json() {
        let king = Card::new(Value::King, Suit::Heart);
        let mut game = crimson_heart_game(vec![king], vec![Jokers::TheJoker(TheJoker::default())]);
        game.set_debuffed_jokers([game.jokers[0].instance_id()].into_iter().collect());

        let json = game.to_json().expect("serialize");
        let restored = Game::from_json(&json).expect("deserialize");

        assert_eq!(restored.debuffed_joker_ids(), game.debuffed_joker_ids());
        let score = restored.calc_score_pure(&[king]).expect("legal play");
        assert_eq!(score.score, 15.0);
    }

    #[test]
    fn test_crimson_heart_rerolls_after_a_played_hand() {
        let king = Card::new(Value::King, Suit::Heart);
        let mut game = crimson_heart_game(
            vec![king],
            vec![
                Jokers::TheJoker(TheJoker::default()),
                Jokers::Juggler(Juggler::default()),
            ],
        );
        game.required_score_override = Some(100_000.0);
        game.plays = 3;
        game.available = Available::from_cards(vec![(king, true)]);
        game.hands_played_this_round = 0;

        game.handle_action(Action::Play()).expect("play");

        assert_eq!(game.hands_played_this_round, 1);
        assert_eq!(game.debuffed_joker_ids().len(), 1);
        let chosen = *game.debuffed_joker_ids().iter().next().unwrap();
        assert!(game
            .jokers
            .iter()
            .any(|joker| joker.instance_id() == chosen));
    }

    #[test]
    fn test_clear_blind_drops_the_disabled_joker() {
        let king = Card::new(Value::King, Suit::Heart);
        let mut game = crimson_heart_game(vec![king], vec![Jokers::TheJoker(TheJoker::default())]);
        game.set_debuffed_jokers([game.jokers[0].instance_id()].into_iter().collect());

        game.clear_blind();

        assert!(game.debuffed_joker_ids().is_empty());
    }

    #[test]
    fn test_crimson_heart_reroll_rebuilds_registry_without_manual_register() {
        use crate::joker::{FacelessJoker, FourFingers, GreedyJoker};
        use std::sync::{Arc, Mutex};

        // Greedy Joker's OnCardScored effect drops out when it is disabled.
        let mut greedy = crimson_heart_game(
            vec![Card::new(Value::King, Suit::Diamond)],
            vec![Jokers::GreedyJoker(GreedyJoker::default())],
        );
        assert_eq!(greedy.effect_registry.on_card_scored.len(), 1);
        greedy.reroll_boss_hand_debuff();
        assert_eq!(greedy.debuffed_joker_ids().len(), 1);
        assert!(greedy.effect_registry.on_card_scored.is_empty());

        // Faceless Joker's OnDiscard effect drops out.
        let mut faceless = crimson_heart_game(
            vec![Card::new(Value::King, Suit::Heart)],
            vec![Jokers::FacelessJoker(FacelessJoker::default())],
        );
        assert_eq!(faceless.effect_registry.on_discard.len(), 1);
        faceless.reroll_boss_hand_debuff();
        assert!(faceless.effect_registry.on_discard.is_empty());

        // Four Fingers' rule flag drops out.
        let mut four = crimson_heart_game(
            vec![Card::new(Value::King, Suit::Club)],
            vec![Jokers::FourFingers(FourFingers::default())],
        );
        assert!(four
            .effect_registry
            .rule_flags
            .contains(&RuleFlag::FourFingers));
        four.reroll_boss_hand_debuff();
        assert!(!four
            .effect_registry
            .rule_flags
            .contains(&RuleFlag::FourFingers));

        // No current Joker registers OnPlay/OnRoundEnd, so seed stale entries
        // to prove the reroll rebuild clears those vectors too.
        let mut stale = crimson_heart_game(
            vec![Card::new(Value::King, Suit::Spade)],
            vec![Jokers::TheJoker(TheJoker::default())],
        );
        stale
            .effect_registry
            .on_play
            .push(Effects::OnPlay(Arc::new(Mutex::new(
                |_: &mut Game, _: MadeHand| {},
            ))));
        stale
            .effect_registry
            .on_round_end
            .push(Effects::OnRoundEnd(Arc::new(Mutex::new(|_: &mut Game| {}))));
        stale.reroll_boss_hand_debuff();
        assert!(stale.effect_registry.on_play.is_empty());
        assert!(stale.effect_registry.on_round_end.is_empty());
    }

    #[test]
    fn test_crimson_heart_discard_draw_rerolls_and_rebuilds_registry() {
        use crate::joker::GreedyJoker;

        let card = Card::new(Value::King, Suit::Diamond);
        let mut game = crimson_heart_game(
            vec![card],
            vec![
                Jokers::GreedyJoker(GreedyJoker::default()),
                Jokers::Juggler(Juggler::default()),
            ],
        );
        let greedy_id = game.jokers[0].instance_id();
        let juggler_id = game.jokers[1].instance_id();
        game.set_debuffed_jokers([greedy_id].into_iter().collect());
        assert!(game.is_joker_debuffed(greedy_id));
        assert!(game.effect_registry.on_card_scored.is_empty());
        assert_eq!(game.joker_hand_delta(), 1, "Juggler is still active");

        game.handle_action(Action::SelectCard(card))
            .expect("select card");
        game.handle_action(Action::Discard()).expect("discard");

        assert!(game.debuffed_joker_ids().contains(&juggler_id));
        assert!(!game.debuffed_joker_ids().contains(&greedy_id));
        assert!(!game.is_joker_debuffed(greedy_id));
        assert_eq!(game.effect_registry.on_card_scored.len(), 1);
        assert_eq!(game.joker_hand_delta(), 0, "Juggler is now disabled");
    }

    #[test]
    fn test_crimson_heart_reroll_never_repeats_previous_joker() {
        use crate::joker::GreedyJoker;

        let mut game = crimson_heart_game(
            Vec::new(),
            vec![
                Jokers::TheJoker(TheJoker::default()),
                Jokers::Juggler(Juggler::default()),
                Jokers::GreedyJoker(GreedyJoker::default()),
            ],
        );
        let first = game.jokers[0].instance_id();
        game.set_debuffed_jokers([first].into_iter().collect());
        let mut previous = first;
        for _ in 0..5 {
            game.reroll_boss_hand_debuff();
            assert_eq!(
                game.debuffed_joker_ids().len(),
                1,
                "Crimson Heart disables exactly one Joker"
            );
            let chosen = *game.debuffed_joker_ids().iter().next().unwrap();
            assert_ne!(chosen, previous, "must exclude the previous choice");
            previous = chosen;
        }
    }

    #[test]
    fn test_crimson_heart_luchador_disable_reenables_debuffed_joker() {
        use crate::joker::{GreedyJoker, Luchador};

        let card = Card::new(Value::King, Suit::Diamond);
        let mut game = crimson_heart_game(
            vec![card],
            vec![
                Jokers::GreedyJoker(GreedyJoker::default()),
                Jokers::Luchador(Luchador::default()),
            ],
        );
        let greedy_id = game.jokers[0].instance_id();
        game.set_debuffed_jokers([greedy_id].into_iter().collect());
        assert!(game.is_joker_debuffed(greedy_id));
        assert!(game.effect_registry.on_card_scored.is_empty());

        game.sell_joker(1).expect("sell luchador");

        assert!(game.boss_disabled_by_luchador);
        assert_eq!(game.active_boss(), None);
        assert!(!game.is_joker_debuffed(greedy_id));
        assert!(game.debuffed_joker_ids().is_empty());
        assert_eq!(game.effect_registry.on_card_scored.len(), 1);
    }

    #[test]
    fn test_crimson_heart_chicot_disable_reenables_debuffed_joker() {
        use crate::joker::{Chicot, GreedyJoker};

        let card = Card::new(Value::King, Suit::Diamond);
        let mut game = crimson_heart_game(
            vec![card],
            vec![Jokers::GreedyJoker(GreedyJoker::default())],
        );
        let greedy_id = game.jokers[0].instance_id();
        game.set_debuffed_jokers([greedy_id].into_iter().collect());
        assert!(game.is_joker_debuffed(greedy_id));

        // Chicot joins mid-round; registration rebuilds and the boss is disabled.
        assert!(game.add_owned_joker(Jokers::Chicot(Chicot::default())));

        assert_eq!(game.active_boss(), None);
        assert!(!game.is_joker_debuffed(greedy_id));
        assert_eq!(game.effect_registry.on_card_scored.len(), 1);
    }

    #[test]
    fn test_crimson_heart_sell_joker_gates_on_sell_effect() {
        use crate::joker::{GreedyJoker, Luchador};

        let mut game = crimson_heart_game(
            Vec::new(),
            vec![
                Jokers::Luchador(Luchador::default()),
                Jokers::GreedyJoker(GreedyJoker::default()),
            ],
        );
        let luchador_id = game.jokers[0].instance_id();
        game.set_debuffed_jokers([luchador_id].into_iter().collect());
        assert!(game.is_joker_debuffed(luchador_id));

        game.sell_joker(0).expect("sell disabled luchador");

        assert!(!game.boss_disabled_by_luchador);
        assert_eq!(game.active_boss(), Some(BossBlind::CrimsonHeart));
        assert!(game.debuffed_joker_ids().is_empty());
    }

    #[test]
    fn test_crimson_heart_pure_and_calc_score_agree_before_and_after_reroll() {
        use crate::joker::{GreedyJoker, ScaryFace};

        let card = Card::new(Value::King, Suit::Diamond);
        let mut game = crimson_heart_game(
            vec![card],
            vec![
                Jokers::GreedyJoker(GreedyJoker::default()),
                Jokers::ScaryFace(ScaryFace::default()),
            ],
        );
        let greedy_id = game.jokers[0].instance_id();

        let direct_score = |game: &Game| {
            let made = SelectHand::new(vec![card])
                .best_hand_with_rules(game.hand_rules())
                .expect("made hand");
            let mut scoring = game.clone();
            scoring.available = Available::from_cards(
                game.available
                    .cards()
                    .iter()
                    .map(|c| (*c, c.id == card.id))
                    .collect(),
            );
            scoring.plays = game.plays.saturating_sub(1);
            scoring.calc_score(made)
        };

        game.set_debuffed_jokers([greedy_id].into_iter().collect());
        let pure_before = game.calc_score_pure(&[card]).expect("pure").score;
        let calc_before = direct_score(&game);
        assert_eq!(pure_before, calc_before);
        // Greedy disabled, Scary Face enabled: 45 chips * 1 mult.
        assert_eq!(pure_before, 45.0);

        game.reroll_boss_hand_debuff();
        let pure_after = game.calc_score_pure(&[card]).expect("pure").score;
        let calc_after = direct_score(&game);
        assert_eq!(pure_after, calc_after);
        // Greedy enabled, Scary Face disabled: 15 chips * (1 + 3) mult.
        assert_eq!(pure_after, 60.0);
    }

    #[test]
    fn test_high_ante_targets_are_finite_and_monotonic() {
        // Client `get_blind_amount` targets (truncated to two significant
        // digits) for the White stake. `Small` uses the base directly;
        // `Big` is x1.5 and a default boss is x2.
        let cases = [
            (15u32, 7.7e16f64, 1.155e17f64, 1.54e17f64),
            (20, 4.3e43, 6.45e43, 8.6e43),
            (30, 2.1e149, 3.15e149, 4.2e149),
            (38, 4.5e288, 6.75e288, 9.0e288),
        ];

        let assert_close = |ante: u32, blind: &str, actual: f64, expected: f64| {
            assert!(actual.is_finite(), "ante {ante} {blind} must be finite");
            assert_ne!(
                actual,
                usize::MAX as f64,
                "ante {ante} {blind} must not saturate to usize::MAX"
            );
            let relative = (actual / expected - 1.0).abs();
            assert!(
                relative < 1e-6,
                "ante {ante} {blind}: {actual:e} not within tolerance of {expected:e}"
            );
        };

        let mut previous_boss = 0.0;
        for (ante, small, big, boss) in cases {
            let game = Game {
                ante_current: Ante::new(ante),
                ..Default::default()
            };
            let mut small_game = game.clone();
            small_game.blind = Some(Blind::Small);
            let mut big_game = game.clone();
            big_game.blind = Some(Blind::Big);
            let mut boss_game = game;
            boss_game.blind = Some(Blind::Boss);

            let small_score = small_game.required_score();
            let big_score = big_game.required_score();
            let boss_score = boss_game.required_score();
            assert_close(ante, "small", small_score, small);
            assert_close(ante, "big", big_score, big);
            assert_close(ante, "boss", boss_score, boss);

            // From ante 20 the target no longer fits in a 64-bit `usize`.
            if ante >= 20 {
                assert!(
                    boss_score > usize::MAX as f64,
                    "ante {ante} boss target must exceed usize"
                );
            }
            assert!(
                boss_score > previous_boss,
                "boss target must increase from {previous_boss:e} to {boss_score:e}"
            );
            previous_boss = boss_score;
        }

        // Ante 39 is past the finite range of `f64`: infinity, not a
        // saturated integer.
        let overflow = Game {
            ante_current: Ante::new(39),
            blind: Some(Blind::Boss),
            ..Default::default()
        };
        assert_eq!(overflow.required_score(), f64::INFINITY);
    }

    #[test]
    fn test_hand_score_survives_huge_chips_and_mult() {
        // 1e200 * 1e100 = 1e300, finite in f64 but far past any integer.
        let mut game = Game::default();
        game.chips = 1e200;
        game.mult = 1e100;
        let hand = SelectHand::new(vec![Card::new(Value::Two, Suit::Spade)])
            .best_hand()
            .unwrap();
        let score = game.calc_score(hand);
        assert!(!score.is_nan());
        assert!(score.is_finite());
        assert!(score > usize::MAX as f64);
        assert!(score >= 1e299);

        // Overflowing the product yields infinity, never NaN.
        assert_eq!(hand_score(f64::MAX, 2.0), f64::INFINITY);
        // A zero operand wins over infinity instead of producing NaN.
        assert_eq!(hand_score(0.0, f64::INFINITY), 0.0);
        assert_eq!(hand_score(f64::INFINITY, 0.0), 0.0);
        assert_eq!(hand_score(f64::INFINITY, f64::INFINITY), f64::INFINITY);

        // A negative/NaN mult value can never poison the pass through the setter.
        game.set_mult_value(-5.0);
        assert_eq!(game.mult_value(), 0.0);
        game.set_mult_value(f64::NAN);
        assert_eq!(game.mult_value(), 0.0);
    }

    #[test]
    fn test_high_ante_scoring_stays_finite() {
        // Play at an endless ante with a deliberately huge starting score
        // pool: the per-hand result must be finite and monotone in the
        // hand level, with no usize cast in the path.
        let mut game = Game::default();
        game.ante_current = Ante::new(30);
        game.chips = 1e100;
        game.mult = 1e40;
        let hand = SelectHand::new(vec![Card::new(Value::Ace, Suit::Heart)])
            .best_hand()
            .unwrap();
        let score = game.calc_score(hand);
        assert!(score.is_finite(), "endless scoring must stay finite");
        assert!(!score.is_nan());
        assert!(score > 1e139);

        let target = Game {
            ante_current: Ante::new(30),
            blind: Some(Blind::Boss),
            ..Default::default()
        }
        .required_score();
        assert!(target.is_finite());
        assert!(score < target, "1e140 is below the ante-30 boss target");
    }

    // --- Tag behavior (one test per tag) ---

    fn apply_tag(g: &mut Game, tag: Tag) {
        g.apply_tag(TagInstance::new(tag));
    }

    #[test]
    fn tag_uncommon_queues_forced_uncommon_rarity() {
        let mut g = Game::default();
        apply_tag(&mut g, Tag::Uncommon);
        assert_eq!(g.next_shop_forced_rarities, vec![Rarity::Uncommon]);
    }

    #[test]
    fn tag_rare_queues_forced_rare_rarity() {
        let mut g = Game::default();
        apply_tag(&mut g, Tag::Rare);
        assert_eq!(g.next_shop_forced_rarities, vec![Rarity::Rare]);
    }

    #[test]
    fn tag_negative_queues_free_negative_joker() {
        let mut g = Game::default();
        apply_tag(&mut g, Tag::Negative);
        assert_eq!(g.next_shop_free_joker_editions, vec![Edition::Negative]);
    }

    #[test]
    fn tag_foil_queues_free_foil_joker() {
        let mut g = Game::default();
        apply_tag(&mut g, Tag::Foil);
        assert_eq!(g.next_shop_free_joker_editions, vec![Edition::Foil]);
    }

    #[test]
    fn tag_holographic_queues_free_holographic_joker() {
        let mut g = Game::default();
        apply_tag(&mut g, Tag::Holographic);
        assert_eq!(g.next_shop_free_joker_editions, vec![Edition::Holographic]);
    }

    #[test]
    fn tag_polychrome_queues_free_polychrome_joker() {
        let mut g = Game::default();
        apply_tag(&mut g, Tag::Polychrome);
        assert_eq!(g.next_shop_free_joker_editions, vec![Edition::Polychrome]);
    }

    #[test]
    fn tag_investment_sets_free_initial_shop_after_boss() {
        // A cleared Boss leaves `blind` None (the ante advanced), while a
        // direct PostBlind state may still say Boss.
        for blind in [None, Some(Blind::Boss)] {
            let mut g = Game::default();
            g.blind = blind;
            apply_tag(&mut g, Tag::Investment);
            assert!(g.next_shop_free_initial, "blind {blind:?}");
        }

        // After Small/Big there was no Boss, so the tag does not set it.
        let mut g = Game::default();
        g.blind = Some(Blind::Big);
        apply_tag(&mut g, Tag::Investment);
        assert!(!g.next_shop_free_initial);
    }

    #[test]
    fn tag_voucher_adds_a_voucher_slot() {
        let mut g = Game::default();
        apply_tag(&mut g, Tag::Voucher);
        assert_eq!(g.next_shop_extra_vouchers, 1);
    }

    #[test]
    fn tag_boss_rerolls_the_upcoming_boss() {
        let mut g = Game::default();
        let before = g.current_boss;
        apply_tag(&mut g, Tag::Boss);
        assert!(g.current_boss.is_some());
        assert_ne!(g.current_boss, before);
    }

    #[test]
    fn tag_standard_queues_a_free_mega_standard_pack() {
        let mut g = Game::default();
        apply_tag(&mut g, Tag::Standard);
        assert_eq!(g.next_shop_free_packs, vec![PackCategory::Standard]);
    }

    #[test]
    fn tag_charm_queues_a_free_mega_arcana_pack() {
        let mut g = Game::default();
        apply_tag(&mut g, Tag::Charm);
        assert_eq!(g.next_shop_free_packs, vec![PackCategory::Arcana]);
    }

    #[test]
    fn tag_meteor_queues_a_free_mega_celestial_pack() {
        let mut g = Game::default();
        apply_tag(&mut g, Tag::Meteor);
        assert_eq!(g.next_shop_free_packs, vec![PackCategory::Celestial]);
    }

    #[test]
    fn tag_buffoon_queues_a_free_mega_buffoon_pack() {
        let mut g = Game::default();
        apply_tag(&mut g, Tag::Buffoon);
        assert_eq!(g.next_shop_free_packs, vec![PackCategory::Buffoon]);
    }

    #[test]
    fn tag_handy_pays_one_dollar_per_hand_played() {
        let mut g = Game::default();
        g.money = 0;
        g.total_hands_played = 7;
        apply_tag(&mut g, Tag::Handy);
        assert_eq!(g.money, 7);
    }

    #[test]
    fn tag_garbage_pays_one_dollar_per_unused_discard() {
        let mut g = Game::default();
        g.money = 0;
        g.unused_discards = 4;
        apply_tag(&mut g, Tag::Garbage);
        assert_eq!(g.money, 4);
    }

    #[test]
    fn tag_ethereal_queues_a_free_spectral_pack() {
        let mut g = Game::default();
        apply_tag(&mut g, Tag::Ethereal);
        assert_eq!(g.next_shop_free_packs, vec![PackCategory::Spectral]);
    }

    #[test]
    fn tag_coupon_marks_initial_shop_jokers_and_consumables_free() {
        let mut g = Game::default();
        apply_tag(&mut g, Tag::Coupon);
        assert!(g.next_shop_coupon);
    }

    #[test]
    fn tag_double_is_inert_when_applied() {
        let mut g = Game::default();
        g.money = 12;
        apply_tag(&mut g, Tag::Double);
        assert_eq!(g.money, 12);
        assert!(g.next_shop_forced_rarities.is_empty());
        assert!(g.tags.is_empty());
    }

    #[test]
    fn tag_juggle_queues_three_extra_hand_cards() {
        let mut g = Game::default();
        apply_tag(&mut g, Tag::Juggle);
        assert_eq!(g.next_round_hand_size_bonus, 3);
    }

    #[test]
    fn tag_d6_makes_next_shop_rerolls_free() {
        let mut g = Game::default();
        apply_tag(&mut g, Tag::D6);
        assert!(g.next_shop_free_rerolls);
    }

    #[test]
    fn tag_top_up_spawns_two_common_jokers_with_no_stickers() {
        let mut g = Game::default();
        apply_tag(&mut g, Tag::TopUp);
        assert_eq!(g.jokers.len(), 2);
        assert!(g.jokers.iter().all(|j| j.edition() == Edition::Base));
        assert!(g.jokers.iter().all(|j| j.stickers() == Stickers::default()));
    }

    #[test]
    fn tag_speed_pays_five_dollars_per_skip() {
        let mut g = Game::default();
        g.money = 0;
        g.skips = 3;
        apply_tag(&mut g, Tag::Speed);
        assert_eq!(g.money, 15);
    }

    #[test]
    fn tag_orbital_upgrades_the_named_hand_by_three_levels() {
        let mut g = Game::default();
        let before = g.planetarium.level(HandRank::Flush).level;
        g.apply_tag(TagInstance::orbital(HandRank::Flush));
        assert_eq!(g.planetarium.level(HandRank::Flush).level, before + 3);
    }

    #[test]
    fn tag_orbital_falls_back_to_the_most_played_hand() {
        let mut g = Game::default();
        g.planetarium.play(HandRank::OnePair);
        g.planetarium.play(HandRank::OnePair);
        let before = g.planetarium.level(HandRank::OnePair).level;
        apply_tag(&mut g, Tag::Orbital);
        assert_eq!(g.planetarium.level(HandRank::OnePair).level, before + 3);
    }

    #[test]
    fn tag_economy_doubles_money_capped_at_forty() {
        let mut g = Game::default();
        g.money = 100;
        apply_tag(&mut g, Tag::Economy);
        assert_eq!(g.money, 140);

        let mut g = Game::default();
        g.money = 12;
        apply_tag(&mut g, Tag::Economy);
        assert_eq!(g.money, 24);
    }

    // --- Tag chains, Double, and timing ---

    #[test]
    fn double_duplicates_the_next_tag_including_orbital_data() {
        let mut g = Game::default();
        // Two Double tags produce two extra copies of the next tag.
        g.add_tag(TagInstance::new(Tag::Double));
        g.add_tag(TagInstance::new(Tag::Double));
        g.add_tag(TagInstance::orbital(HandRank::Flush));

        assert_eq!(g.tags.len(), 3);
        assert!(g
            .tags
            .iter()
            .all(|t| t.tag == Tag::Orbital && t.orbital_hand == Some(HandRank::Flush)));
        assert!(g.tags.iter().all(|t| t.tag != Tag::Double));

        // A second Double banks normally and is never duplicated by itself.
        g.add_tag(TagInstance::new(Tag::Double));
        assert_eq!(g.tags.len(), 4);
        assert_eq!(g.tags[3].tag, Tag::Double);
    }

    #[test]
    fn multi_tag_chain_pays_in_tag_order_before_shop_entry() {
        let mut g = Game {
            stage: Stage::PostBlind(),
            ..Default::default()
        };
        g.money = 0;
        g.total_hands_played = 4;
        g.unused_discards = 2;
        g.skips = 3;
        g.tags = vec![
            Tag::Handy.into(),
            Tag::Garbage.into(),
            Tag::Speed.into(),
            Tag::Economy.into(),
        ];

        g.cashout().expect("cashout");

        // Handy +4, Garbage +2, Speed +15, then Economy doubles 21 -> 42.
        assert_eq!(g.money, 42);
        assert!(g.tags.is_empty());
        assert_eq!(g.stage, Stage::Shop());
    }

    #[test]
    fn cashout_applies_immediate_tags_before_shop_generation() {
        let mut g = Game {
            stage: Stage::PostBlind(),
            ..Default::default()
        };
        g.money = 10;
        g.reward = 5;
        g.total_hands_played = 3;
        g.tags = vec![Tag::Handy.into()];

        g.cashout().expect("cashout");

        assert_eq!(g.money, 18, "Handy $3 + reward $5 on top of $10");
        assert_eq!(g.stage, Stage::Shop());
        assert!(g.tags.is_empty());
    }

    #[test]
    fn juggle_affects_exactly_one_round() {
        let mut g = Game::default();
        g.start();
        let base = g.hand_size();
        apply_tag(&mut g, Tag::Juggle);

        g.select_blind(Blind::Small).expect("select small");
        assert_eq!(g.hand_size(), base + 3);
        assert_eq!(g.available.cards().len(), base + 3);

        g.clear_blind();
        assert_eq!(g.next_round_hand_size_bonus, 0);
        assert_eq!(g.hand_size(), base);
    }

    #[test]
    fn skip_grants_the_blind_tag_and_banks_it_for_cashout() {
        let mut g = Game::default();
        g.start();
        g.small_blind_tag = Tag::Speed;
        g.skip_blind(Blind::Small).expect("skip small");

        assert_eq!(g.skips, 1);
        assert_eq!(g.tags, vec![TagInstance::new(Tag::Speed)]);
        assert_eq!(g.stage, Stage::PreBlind());
    }

    // --- Pending shop tags consumed by shop generation (1.3b) ---

    fn cashout_with_tags(tags: &[Tag]) -> Game {
        let mut g = Game {
            stage: Stage::PostBlind(),
            ..Default::default()
        };
        g.money = 100;
        g.tags = tags.iter().copied().map(TagInstance::new).collect();
        g.cashout().expect("cashout");
        g
    }

    fn seeded_cashout_with_tags(seed: u64, tags: &[Tag]) -> Game {
        let config = Config {
            seed: Some(seed),
            ..Config::default()
        };
        let mut g = Game::new(config);
        g.stage = Stage::PostBlind();
        g.money = 100;
        g.tags = tags.iter().copied().map(TagInstance::new).collect();
        g.cashout().expect("cashout");
        g
    }

    #[test]
    fn cashout_consumes_forced_rarity_tags_in_order() {
        let g = cashout_with_tags(&[Tag::Rare, Tag::Uncommon]);

        // The initial stock is never free, so these are exactly the Jokers
        // the rarity tags appended, in queue order.
        let added: Vec<Rarity> = g
            .shop
            .jokers
            .iter()
            .filter(|offer| offer.free)
            .map(|offer| offer.item.rarity())
            .collect();
        assert_eq!(added, vec![Rarity::Rare, Rarity::Uncommon]);
        assert!(g.next_shop_forced_rarities.is_empty());
    }

    #[test]
    fn cashout_applies_each_free_joker_edition_to_initial_stock() {
        for (tag, edition) in [
            (Tag::Negative, Edition::Negative),
            (Tag::Foil, Edition::Foil),
            (Tag::Holographic, Edition::Holographic),
            (Tag::Polychrome, Edition::Polychrome),
        ] {
            let mut applied = false;
            for seed in 0..200 {
                let g = seeded_cashout_with_tags(seed, &[tag]);
                assert!(g.next_shop_free_joker_editions.is_empty());
                if g.shop
                    .jokers
                    .iter()
                    .any(|offer| offer.free && offer.item.edition() == edition)
                {
                    applied = true;
                    break;
                }
            }
            assert!(applied, "no seeded shop applied {edition:?}");
        }
    }

    #[test]
    fn cashout_applies_queued_joker_editions_in_order() {
        for seed in 0..500 {
            let g = seeded_cashout_with_tags(seed, &[Tag::Negative, Tag::Foil]);
            let free_editions: Vec<Edition> = g
                .shop
                .jokers
                .iter()
                .filter(|offer| offer.free)
                .map(|offer| offer.item.edition())
                .collect();
            if free_editions.len() == 2 {
                assert_eq!(free_editions, vec![Edition::Negative, Edition::Foil]);
                assert!(g.next_shop_free_joker_editions.is_empty());
                return;
            }
        }
        panic!("no seeded shop rolled two base-edition Jokers");
    }

    #[test]
    fn free_joker_edition_is_dropped_when_no_base_joker_is_available() {
        let mut g = Game {
            stage: Stage::PostBlind(),
            ..Default::default()
        };
        g.money = 100;
        g.cashout().expect("cashout");

        // Replace the generated stock with a single already-editioned Joker.
        g.shop.jokers.clear();
        let mut joker = Jokers::TheJoker(TheJoker::default());
        joker.set_edition(Edition::Holographic);
        g.shop.jokers.push(JokerOffer::new(joker));
        g.next_shop_free_joker_editions = vec![Edition::Foil];

        g.apply_pending_shop_tags();

        assert!(g.next_shop_free_joker_editions.is_empty());
        assert_eq!(g.shop.jokers.len(), 1, "no synthetic Joker is created");
        assert!(!g.shop.jokers[0].free);
        assert_eq!(g.shop.jokers[0].item.edition(), Edition::Holographic);
    }

    #[test]
    fn cashout_investment_frees_initial_jokers_consumables_and_packs() {
        let g = cashout_with_tags(&[Tag::Investment]);

        assert!(!g.next_shop_free_initial);
        assert!(!g.shop.jokers.is_empty() || !g.shop.consumables.is_empty());
        assert!(g.shop.jokers.iter().all(|offer| offer.free));
        assert!(g.shop.consumables.iter().all(|offer| offer.free));
        assert_eq!(g.shop.packs.len(), 2);
        assert!(g.shop.packs.iter().all(|offer| offer.free));
        // Investment does not cover vouchers or playing cards.
        assert!(g.shop.vouchers.iter().all(|offer| !offer.free));
        assert!(g.shop.cards.iter().all(|offer| !offer.free));
    }

    #[test]
    fn cashout_coupon_frees_only_initial_jokers_and_consumables() {
        let g = cashout_with_tags(&[Tag::Coupon]);

        assert!(!g.next_shop_coupon);
        assert!(!g.shop.jokers.is_empty() || !g.shop.consumables.is_empty());
        assert!(g.shop.jokers.iter().all(|offer| offer.free));
        assert!(g.shop.consumables.iter().all(|offer| offer.free));
        assert!(g.shop.packs.iter().all(|offer| !offer.free));
        assert!(g.shop.vouchers.iter().all(|offer| !offer.free));
        assert!(g.shop.cards.iter().all(|offer| !offer.free));
    }

    #[test]
    fn cashout_voucher_tag_adds_an_extra_offer() {
        let g = cashout_with_tags(&[Tag::Voucher]);

        // The normal ante offer plus the tag's additional voucher.
        assert_eq!(g.shop.vouchers.len(), 2);
        assert_ne!(g.shop.vouchers[0].item, g.shop.vouchers[1].item);
        assert!(g
            .shop
            .vouchers
            .iter()
            .all(|offer| !offer.free && !offer.owned));
        assert_eq!(g.next_shop_extra_vouchers, 0);
    }

    #[test]
    fn cashout_tag_packs_are_mega_except_ethereal() {
        let g = cashout_with_tags(&[
            Tag::Standard,
            Tag::Charm,
            Tag::Meteor,
            Tag::Buffoon,
            Tag::Ethereal,
        ]);

        // Two normal shelf packs, then one tag pack per queued category.
        assert_eq!(g.shop.packs.len(), 7);
        let expected = [
            (PackCategory::Standard, PackSize::Mega),
            (PackCategory::Arcana, PackSize::Mega),
            (PackCategory::Celestial, PackSize::Mega),
            (PackCategory::Buffoon, PackSize::Mega),
            (PackCategory::Spectral, PackSize::Normal),
        ];
        for (offer, (category, size)) in g.shop.packs[2..].iter().zip(expected) {
            assert_eq!(offer.item.category, category);
            assert_eq!(offer.item.size, size);
            assert!(offer.free);
            assert_eq!(offer.cost, offer.item.cost());
            let expected_count = balatro_seed::pack_card_count(category, size) as usize;
            assert_eq!(offer.item.contents.len(), expected_count);
        }
        assert!(g.next_shop_free_packs.is_empty());
    }

    #[test]
    fn cashout_tag_celestial_pack_respects_telescope() {
        let mut g = Game {
            stage: Stage::PostBlind(),
            ..Default::default()
        };
        g.money = 100;
        g.vouchers.redeem(Voucher::Telescope);
        g.planetarium.play(HandRank::Flush);
        g.tags = vec![Tag::Meteor.into()];

        g.cashout().expect("cashout");

        let pack = g.shop.packs.last().expect("tag-granted pack");
        assert!(pack.free);
        assert_eq!(pack.item.category, PackCategory::Celestial);
        assert!(
            pack.item.contents.iter().any(|content| matches!(
                content,
                PackContent::Planet(planet) if planet.hand_rank() == HandRank::Flush
            )),
            "Telescope should put the most played Planet in a tag-granted pack"
        );
    }

    #[test]
    fn cashout_d6_starts_the_next_shop_reroll_at_zero() {
        let mut g = cashout_with_tags(&[Tag::D6]);

        assert_eq!(g.reroll_cost, 0);
        assert!(!g.next_shop_free_rerolls);

        let before = g.money;
        g.reroll().expect("first reroll");
        assert_eq!(g.money, before, "the first reroll is free");
        assert_eq!(g.reroll_cost, 1);

        g.reroll().expect("second reroll");
        assert_eq!(g.money, before - 1, "the second reroll costs $1");
        assert_eq!(g.reroll_cost, 2);
    }

    #[test]
    fn cashout_clears_every_pending_shop_tag_field() {
        let g = cashout_with_tags(&[
            Tag::Uncommon,
            Tag::Rare,
            Tag::Negative,
            Tag::Foil,
            Tag::Holographic,
            Tag::Polychrome,
            Tag::Investment,
            Tag::Voucher,
            Tag::Standard,
            Tag::Charm,
            Tag::Meteor,
            Tag::Buffoon,
            Tag::Ethereal,
            Tag::Coupon,
            Tag::D6,
        ]);

        assert!(g.tags.is_empty());
        assert!(g.next_shop_forced_rarities.is_empty());
        assert!(!g.next_shop_free_initial);
        assert!(g.next_shop_free_joker_editions.is_empty());
        assert_eq!(g.next_shop_extra_vouchers, 0);
        assert!(g.next_shop_free_packs.is_empty());
        assert!(!g.next_shop_free_rerolls);
        assert!(!g.next_shop_coupon);
    }

    #[test]
    fn reroll_does_not_reapply_initial_shop_tags() {
        let mut g = cashout_with_tags(&[Tag::Coupon, Tag::Standard]);

        assert_eq!(g.shop.packs.len(), 3);
        assert!(g.shop.packs[2].free);
        assert!(g.shop.jokers.iter().all(|offer| offer.free));
        assert!(g.shop.consumables.iter().all(|offer| offer.free));

        g.reroll().expect("reroll");

        assert_eq!(g.shop.packs.len(), 3, "rerolls leave packs alone");
        assert!(g.shop.packs[2].free);
        assert!(
            !g.shop.jokers.is_empty() || !g.shop.consumables.is_empty(),
            "the rerolled shelf has cards"
        );
        assert!(g.shop.jokers.iter().all(|offer| !offer.free));
        assert!(g.shop.consumables.iter().all(|offer| !offer.free));
    }
}
