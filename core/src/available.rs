use crate::action::{MoveDirection, SortBy};
use crate::card::{Card, Enhancement, Suit, Value};
use crate::error::GameError;
use itertools::Itertools;
use std::cmp::Ordering;

/// Mirrors `Card:get_nominal` from the Balatro client. The suit term is
/// scaled by 1000 for suit sorts. Stone cards set the scale negative, which
/// reverses the suit contribution (diamonds first, spades last) while the
/// rank term still raises the value.
fn client_nominal(card: &Card, suit_sort: bool) -> f64 {
    let mut mult = if suit_sort { 1000.0 } else { 1.0 };
    if card.enhancement == Some(Enhancement::Stone) {
        mult = -1000.0;
    }
    let (nominal, face) = match card.value {
        Value::Two => (2.0, 0.0),
        Value::Three => (3.0, 0.0),
        Value::Four => (4.0, 0.0),
        Value::Five => (5.0, 0.0),
        Value::Six => (6.0, 0.0),
        Value::Seven => (7.0, 0.0),
        Value::Eight => (8.0, 0.0),
        Value::Nine => (9.0, 0.0),
        Value::Ten => (10.0, 0.0),
        Value::Jack => (10.0, 0.1),
        Value::Queen => (10.0, 0.2),
        Value::King => (10.0, 0.3),
        Value::Ace => (11.0, 0.4),
    };
    let (suit, suit_original) = match card.suit {
        Suit::Diamond => (0.01, 0.001),
        Suit::Club => (0.02, 0.002),
        Suit::Heart => (0.03, 0.003),
        Suit::Spade => (0.04, 0.004),
    };
    // `unique_val` breaks exact ties by creation order; `card.id` is the
    // client's monotonically increasing creation id (`sort_id`).
    let unique = 1.0 - card.id as f64 / 1_603_301.0;
    nominal + suit * mult + suit_original * 0.0001 * mult + face + 0.000001 * unique
}

fn compare_nominal(a: &Card, b: &Card, suit_sort: bool) -> Ordering {
    client_nominal(b, suit_sort)
        .partial_cmp(&client_nominal(a, suit_sort))
        .unwrap_or(Ordering::Equal)
        .then_with(|| a.id.cmp(&b.id))
}

/// Return `cards` in the client's hand-sort order without mutating them.
///
/// This is the public counterpart to [`Available::sort`] for callers that do
/// not own an `Available` (for example belief-state sampling in the parent
/// crate). Both paths share [`compare_nominal`], so they cannot drift.
pub fn sort_by_client(cards: &[Card], sort_by: SortBy) -> Vec<Card> {
    let suit_sort = matches!(sort_by, SortBy::Suit);
    let mut sorted = cards.to_vec();
    sorted.sort_by(|a, b| compare_nominal(a, b, suit_sort));
    sorted
}

/// Return the ids of `cards` in the client's hand-sort order.
pub fn sorted_ids(cards: &[Card], sort_by: SortBy) -> Vec<usize> {
    sort_by_client(cards, sort_by)
        .iter()
        .map(|card| card.id)
        .collect()
}

/// Available is the set of cards drawn from deck and available for
/// moving, selecting, playing and discarding.
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[derive(Debug, Clone, Default)]
pub struct Available {
    // Tuple (card, bool) where bool represents if card is selected or not
    cards: Vec<(Card, bool)>,
}

impl Available {
    /// Build an available area from external state (for example a live game
    /// observation), preserving each card's selected flag.
    pub fn from_cards(cards: Vec<(Card, bool)>) -> Self {
        Self { cards }
    }

    pub(crate) fn select_card(&mut self, card: Card) -> Result<(), GameError> {
        if let Some((i, _)) = self.cards.iter().find_position(|(c, _a)| c.id == card.id) {
            self.cards[i].1 = true;
            Ok(())
        } else {
            Err(GameError::NoCardMatch)
        }
    }

    pub(crate) fn deselect_card(&mut self, card: Card) -> Result<(), GameError> {
        if let Some((i, _)) = self.cards.iter().find_position(|(c, _a)| c.id == card.id) {
            self.cards[i].1 = false;
            Ok(())
        } else {
            Err(GameError::NoCardMatch)
        }
    }

    pub fn selected(&self) -> Vec<Card> {
        self.cards
            .iter()
            .filter(|(_c, a)| *a)
            .map(|(c, _a)| *c)
            .collect()
    }

    pub fn not_selected(&self) -> Vec<Card> {
        self.cards
            .iter()
            .filter(|(_, s)| !*s)
            .map(|(c, _)| *c)
            .collect()
    }

    pub(crate) fn card_from_index(&self, i: usize) -> Option<Card> {
        if i >= self.cards.len() {
            return None;
        }
        Some(self.cards[i].0)
    }

    pub(crate) fn remove_selected(&mut self) -> usize {
        let remove_count = self.selected().len();
        self.cards.retain(|(_c, a)| !*a);
        remove_count
    }

    /// Remove cards by id, preserving the selection flag of every remaining
    /// card. Used by boss discards, where the discarded cards are not the
    /// player's current selection.
    pub(crate) fn remove_cards(&mut self, ids: &[usize]) -> usize {
        let before = self.cards.len();
        self.cards.retain(|(card, _)| !ids.contains(&card.id));
        before - self.cards.len()
    }

    pub(crate) fn move_card(
        &mut self,
        direction: MoveDirection,
        card: Card,
    ) -> Result<(), GameError> {
        if let Some((i, _)) = self.cards.iter().find_position(|(c, _)| c.id == card.id) {
            match direction {
                MoveDirection::Left => {
                    if i == 0 {
                        return Err(GameError::InvalidMoveDirection);
                    }
                    self.cards.swap(i, i - 1);
                    Ok(())
                }
                MoveDirection::Right => {
                    if i >= self.cards.len() - 1 {
                        return Err(GameError::InvalidMoveDirection);
                    }
                    self.cards.swap(i, i + 1);
                    Ok(())
                }
            }
        } else {
            Err(GameError::NoCardMatch)
        }
    }

    pub(crate) fn remove_by_id(&mut self, id: usize) {
        self.cards.retain(|(c, _)| c.id != id);
    }

    pub(crate) fn mutate_card<F: Fn(&mut Card)>(&mut self, id: usize, f: F) {
        if let Some((c, _)) = self.cards.iter_mut().find(|(c, _)| c.id == id) {
            f(c);
        }
    }

    pub(crate) fn empty(&mut self) {
        self.cards = Vec::new();
    }

    pub(crate) fn extend(&mut self, cards: Vec<Card>) {
        for c in cards {
            self.cards.push((c, false));
        }
    }

    pub(crate) fn sort(&mut self, sort_by: SortBy) {
        match sort_by {
            SortBy::Rank => self.sort_by_rank(),
            SortBy::Suit => self.sort_by_suit(),
        }
    }

    fn sort_by_rank(&mut self) {
        self.cards
            .sort_by(|(a, _), (b, _)| compare_nominal(a, b, false));
    }

    fn sort_by_suit(&mut self) {
        self.cards
            .sort_by(|(a, _), (b, _)| compare_nominal(a, b, true));
    }

    pub fn cards(&self) -> Vec<Card> {
        self.cards.iter().map(|(c, _)| *c).collect()
    }

    pub(crate) fn cards_and_selected(&self) -> Vec<(Card, bool)> {
        self.cards.clone()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::card::{Suit, Value};

    #[test]
    fn test_select_card() {
        let ace = Card::new(Value::Ace, Suit::Heart);
        let king = Card::new(Value::King, Suit::Diamond);
        let mut a = Available::default();
        a.extend(vec![ace, king]);
        assert_eq!(a.selected().len(), 0);

        a.select_card(ace).unwrap();
        assert_eq!(a.selected().len(), 1);

        let selected = a.selected();
        assert_eq!(selected[0], ace);
        let not_selected = a.not_selected();
        assert_eq!(not_selected[0], king);
    }

    #[test]
    fn test_card_from_index() {
        let ace = Card::new(Value::Ace, Suit::Heart);
        let king = Card::new(Value::King, Suit::Diamond);
        let mut a = Available::default();
        assert_eq!(a.card_from_index(0), None);

        a.extend(vec![ace, king]);
        assert_eq!(a.card_from_index(0), Some(ace));
        assert_eq!(a.card_from_index(1), Some(king));
    }

    #[test]
    fn test_move_card() {
        let ace = Card::new(Value::Ace, Suit::Heart);
        let king = Card::new(Value::King, Suit::Diamond);
        let mut a = Available::default();
        a.extend(vec![ace, king]);
        assert_eq!(a.card_from_index(0), Some(ace));
        assert_eq!(a.card_from_index(1), Some(king));

        a.move_card(MoveDirection::Right, ace).unwrap();
        assert_eq!(a.card_from_index(0), Some(king));
        assert_eq!(a.card_from_index(1), Some(ace));

        let res = a.move_card(MoveDirection::Right, ace);
        assert!(res.is_err());
    }

    fn card(value: Value, suit: Suit, id: usize) -> Card {
        let mut card = Card::new(value, suit);
        card.id = id;
        card
    }

    fn deck_with_ties() -> Vec<Card> {
        let mut seven_spade_wild = card(Value::Seven, Suit::Spade, 10);
        seven_spade_wild.enhancement = Some(Enhancement::Wild);
        let mut seven_heart_wild = card(Value::Seven, Suit::Heart, 11);
        seven_heart_wild.enhancement = Some(Enhancement::Wild);
        let mut seven_club_wild = card(Value::Seven, Suit::Club, 13);
        seven_club_wild.enhancement = Some(Enhancement::Wild);
        let mut seven_diamond_wild = card(Value::Seven, Suit::Diamond, 14);
        seven_diamond_wild.enhancement = Some(Enhancement::Wild);

        let mut stones: Vec<Card> = [
            (Value::Five, Suit::Diamond, 16),
            (Value::Ace, Suit::Club, 17),
            (Value::Queen, Suit::Club, 18),
            (Value::Five, Suit::Club, 19),
            (Value::Five, Suit::Heart, 20),
            (Value::Five, Suit::Spade, 21),
        ]
        .into_iter()
        .map(|(value, suit, id)| {
            let mut card = card(value, suit, id);
            card.enhancement = Some(Enhancement::Stone);
            card
        })
        .collect();

        let mut cards = vec![
            seven_spade_wild,
            seven_heart_wild,
            card(Value::Seven, Suit::Club, 12),
            seven_club_wild,
            seven_diamond_wild,
            card(Value::Eight, Suit::Diamond, 15),
            card(Value::Seven, Suit::Club, 22),
        ];
        cards.append(&mut stones);
        cards
    }

    #[test]
    fn test_sort_by_rank() {
        let mut a = Available::default();
        a.extend(deck_with_ties());
        a.sort(SortBy::Rank);

        // Client order: 8D, wild 7S/7H, the three 7C by creation id, wild 7D,
        // then Stone cards (diamond first because the suit term is negated).
        let ids: Vec<usize> = a.cards().iter().map(|card| card.id).collect();
        assert_eq!(
            ids,
            vec![15, 10, 11, 12, 13, 22, 14, 16, 17, 18, 19, 20, 21]
        );
    }

    #[test]
    fn test_sort_by_suit() {
        let mut a = Available::default();
        a.extend(deck_with_ties());
        a.sort(SortBy::Suit);

        // Wild cards stay in their printed suit group, and Stone cards sort
        // last with the negated suit order (diamonds, clubs, hearts, spades).
        let ids: Vec<usize> = a.cards().iter().map(|card| card.id).collect();
        assert_eq!(
            ids,
            vec![10, 11, 12, 13, 22, 15, 14, 16, 17, 18, 19, 20, 21]
        );
    }

    #[test]
    fn test_public_sort_helpers_match_available_sort() {
        for sort_by in [SortBy::Rank, SortBy::Suit] {
            let cards = deck_with_ties();

            let mut available = Available::default();
            available.extend(cards.clone());
            available.sort(sort_by);
            let expected = available.cards();

            assert_eq!(sort_by_client(&cards, sort_by), expected);
            assert_eq!(
                sorted_ids(&cards, sort_by),
                expected.iter().map(|card| card.id).collect::<Vec<_>>()
            );
        }
    }
}
