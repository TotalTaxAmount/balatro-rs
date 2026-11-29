use crate::card::Card;
use crate::joker::Jokers;
use crate::rank::HandRank;
use crate::voucher::Voucher;

/// What caused a `ScoreStep`'s chips/mult change.
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[derive(Debug, Clone, PartialEq)]
pub enum ScoreSource {
    HandLevel(HandRank),
    PlayedCard(Card),
    // stone cards always score +50 chips, even as kickers outside the
    // played hand's own scoring subset
    StoneKicker(Card),
    HeldCard(Card),
    Joker(Jokers),
    // Observatory is the only voucher that touches a scoring pass
    Voucher(Voucher),
}

/// One step in a scoring pass.
///
/// Every chips/mult value is `f64` so endless-mode scores can exceed the
/// range of an integer. `mult_after` already includes any fractional part
/// (there is no separate fraction field any more).
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[derive(Debug, Clone, PartialEq)]
pub struct ScoreStep {
    pub source: ScoreSource,
    pub chips_before: f64,
    pub chips_after: f64,
    pub mult_before: f64,
    pub mult_after: f64,
    pub retrigger: bool,
}

impl ScoreStep {
    pub fn delta_chips(&self) -> f64 {
        self.chips_after - self.chips_before
    }

    pub fn delta_mult(&self) -> f64 {
        self.mult_after - self.mult_before
    }

    /// Full mult after the step (fractional part included).
    pub fn mult_value_after(&self) -> f64 {
        self.mult_after
    }

    /// Human-readable summary, e.g. "K♠: +10 Chips" or "Mime (retrigger)".
    pub fn describe(&self) -> String {
        let label = match &self.source {
            ScoreSource::HandLevel(rank) => format!("{rank:?}"),
            ScoreSource::PlayedCard(c) => c.to_string(),
            ScoreSource::StoneKicker(c) => format!("{c} (stone kicker)"),
            ScoreSource::HeldCard(c) => format!("{c} (held)"),
            ScoreSource::Joker(j) => j.name().to_string(),
            ScoreSource::Voucher(v) => v.name().to_string(),
        };

        let mut parts = Vec::new();
        let dc = self.delta_chips();
        if dc != 0.0 {
            // `{:+}` on f64 prints "+10", "+1.5", "-4" without a trailing
            // ".0" for whole numbers, so integer deltas stay readable.
            parts.push(format!("{dc:+} Chips"));
        }
        let dm = self.delta_mult();
        if dm != 0.0 {
            parts.push(format!("{dm:+} Mult"));
        }

        let suffix = if self.retrigger { " (retrigger)" } else { "" };
        if parts.is_empty() {
            format!("{label}{suffix}")
        } else {
            format!("{label}: {}{suffix}", parts.join(", "))
        }
    }
}

/// Ordered ledger of every `ScoreStep` a `calc_score_traced` call produced.
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ScoreTrace(pub Vec<ScoreStep>);

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_describe_formats_chips_and_mult() {
        let step = ScoreStep {
            source: ScoreSource::HandLevel(HandRank::TwoPair),
            chips_before: 0.0,
            chips_after: 10.0,
            mult_before: 1.0,
            mult_after: 3.0,
            retrigger: false,
        };
        assert_eq!(step.describe(), "TwoPair: +10 Chips, +2 Mult");
    }

    #[test]
    fn test_describe_marks_retrigger() {
        #[cfg(feature = "colored")]
        colored::control::set_override(false);
        let card = Card::new(crate::card::Value::King, crate::card::Suit::Spade);
        let step = ScoreStep {
            source: ScoreSource::PlayedCard(card),
            chips_before: 10.0,
            chips_after: 20.0,
            mult_before: 2.0,
            mult_after: 2.0,
            retrigger: true,
        };
        assert_eq!(step.describe(), "K♠: +10 Chips (retrigger)");
    }

    #[test]
    fn test_describe_no_delta() {
        #[cfg(feature = "colored")]
        colored::control::set_override(false);
        let card = Card::new(crate::card::Value::Ace, crate::card::Suit::Heart);
        let step = ScoreStep {
            source: ScoreSource::HeldCard(card),
            chips_before: 5.0,
            chips_after: 5.0,
            mult_before: 1.0,
            mult_after: 1.0,
            retrigger: false,
        };
        assert_eq!(step.describe(), "A♥ (held)");
    }

    #[test]
    fn test_describe_joker_uses_short_name() {
        // joker_display() bakes in cost/rarity/desc, too verbose per step.
        use crate::joker::{Jokers, TheJoker};
        let step = ScoreStep {
            source: ScoreSource::Joker(Jokers::TheJoker(TheJoker::default())),
            chips_before: 9.0,
            chips_after: 9.0,
            mult_before: 1.0,
            mult_after: 5.0,
            retrigger: false,
        };
        assert_eq!(step.describe(), "Joker: +4 Mult");
    }

    #[test]
    fn test_describe_keeps_fractional_mult_readable() {
        let step = ScoreStep {
            source: ScoreSource::HandLevel(HandRank::Flush),
            chips_before: 0.0,
            chips_after: 35.0,
            mult_before: 1.0,
            mult_after: 1.5,
            retrigger: false,
        };
        assert_eq!(step.describe(), "Flush: +35 Chips, +0.5 Mult");
        assert_eq!(step.delta_chips(), 35.0);
        assert_eq!(step.delta_mult(), 0.5);
        assert_eq!(step.mult_value_after(), 1.5);
    }

    #[test]
    fn test_delta_handles_endless_scale_values() {
        let step = ScoreStep {
            source: ScoreSource::HandLevel(HandRank::HighCard),
            chips_before: 1.0e288,
            chips_after: 2.5e288,
            mult_before: 1.0e20,
            mult_after: 1.5e20,
            retrigger: false,
        };
        assert!((step.delta_chips() / 1.5e288 - 1.0).abs() < 1e-12);
        assert!((step.delta_mult() / 0.5e20 - 1.0).abs() < 1e-12);
        // No panic, no usize cast, no NaN.
        assert!(!step.describe().is_empty());
    }
}
