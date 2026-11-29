#![allow(non_upper_case_globals)]

use std::convert::TryFrom;
use std::fmt;

/// An ante level. Endless mode continues past ante 8, so this is an
/// unbounded number rather than a closed enum.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Ante(u32);

impl Ante {
    pub const Zero: Self = Self(0);
    pub const One: Self = Self(1);
    pub const Two: Self = Self(2);
    pub const Three: Self = Self(3);
    pub const Four: Self = Self(4);
    pub const Five: Self = Self(5);
    pub const Six: Self = Self(6);
    pub const Seven: Self = Self(7);
    pub const Eight: Self = Self(8);

    pub const fn new(value: u32) -> Self {
        Self(value)
    }

    pub const fn value(self) -> u32 {
        self.0
    }

    pub fn as_usize(self) -> usize {
        self.0 as usize
    }

    pub fn as_i32(self) -> i32 {
        i32::try_from(self.0).unwrap_or(i32::MAX)
    }

    /// Base chip requirement for the ante. Antes above 8 use Balatro's
    /// endless scaling formula (`get_blind_amount` on the White stake).
    ///
    /// Returns `f64` because endless scaling outgrows integer scoring
    /// fast: ante 15 is already ~7.7e16 (past `u32`) and ante 20 is ~4.3e43
    /// (past 64-bit `usize`). Ante 38 is the last finite ante (≈4.5e288);
    /// from ante 39 the formula overflows the range of `f64` and this
    /// returns [`f64::INFINITY`], which callers propagate rather than
    /// saturating to an integer.
    pub fn base(self) -> f64 {
        match self.0 {
            0 => 100.0,
            1 => 300.0,
            2 => 800.0,
            3 => 2_000.0,
            4 => 5_000.0,
            5 => 11_000.0,
            6 => 20_000.0,
            7 => 35_000.0,
            8 => 50_000.0,
            ante => endless_base(ante),
        }
    }

    pub fn next(self, max: Self) -> Option<Self> {
        if self.0 >= max.0 {
            return None;
        }
        self.0.checked_add(1).map(Self)
    }

    /// One ante lower, `None` at `Zero`. The Hieroglyph/Petroglyph
    /// vouchers ("-1 Ante") move a run backwards along this.
    pub fn prev(self) -> Option<Self> {
        self.0.checked_sub(1).map(Self)
    }

    fn name(self) -> Option<&'static str> {
        Some(match self.0 {
            0 => "Zero",
            1 => "One",
            2 => "Two",
            3 => "Three",
            4 => "Four",
            5 => "Five",
            6 => "Six",
            7 => "Seven",
            8 => "Eight",
            _ => return None,
        })
    }

    #[cfg(feature = "serde")]
    fn from_name(name: &str) -> Option<Self> {
        Some(match name {
            "Zero" => Self::Zero,
            "One" => Self::One,
            "Two" => Self::Two,
            "Three" => Self::Three,
            "Four" => Self::Four,
            "Five" => Self::Five,
            "Six" => Self::Six,
            "Seven" => Self::Seven,
            "Eight" => Self::Eight,
            _ => return None,
        })
    }
}

/// Port of `get_blind_amount` for antes above 8 with the standard White
/// stake scaling (`k = 0.75`, base 50,000). Values are truncated to the
/// leading significant digits exactly like the client.
///
/// The whole computation stays in `f64`. Casting through `usize` would
/// truncate/round once the target exceeds `usize::MAX` (ante 20 and
/// beyond), and would lose precision well before that. When the formula
/// overflows `f64` (ante 39 and beyond) this returns [`f64::INFINITY`] so
/// the loss of range is explicit instead of silently saturating.
fn endless_base(ante: u32) -> f64 {
    let k = 0.75f64;
    let base = 50_000f64;
    let c = (ante - 8) as f64;
    let d = 1.0 + 0.2 * c;
    let amount = (base * (1.6 + (k * c).powf(d)).powf(c)).floor();
    if !amount.is_finite() {
        return f64::INFINITY;
    }
    let magnitude = 10f64.powi(amount.log10().floor() as i32 - 1);
    amount - amount % magnitude
}

impl fmt::Debug for Ante {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.name() {
            Some(name) => formatter.write_str(name),
            None => write!(formatter, "Ante({})", self.0),
        }
    }
}

impl TryFrom<usize> for Ante {
    type Error = ();

    fn try_from(i: usize) -> Result<Self, Self::Error> {
        u32::try_from(i).map(Self).map_err(|_| ())
    }
}

impl From<u32> for Ante {
    fn from(value: u32) -> Self {
        Self(value)
    }
}

impl From<u8> for Ante {
    fn from(value: u8) -> Self {
        Self(value.into())
    }
}

#[cfg(feature = "serde")]
impl serde::Serialize for Ante {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: serde::Serializer,
    {
        match self.name() {
            Some(name) => serializer.serialize_str(name),
            None => serializer.serialize_u32(self.0),
        }
    }
}

#[cfg(feature = "serde")]
impl<'de> serde::Deserialize<'de> for Ante {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        struct AnteVisitor;

        impl serde::de::Visitor<'_> for AnteVisitor {
            type Value = Ante;

            fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                formatter.write_str("an ante name such as \"Eight\" or a non-negative integer")
            }

            fn visit_u64<E>(self, value: u64) -> Result<Self::Value, E>
            where
                E: serde::de::Error,
            {
                u32::try_from(value)
                    .map(Ante)
                    .map_err(|_| E::custom("ante is out of range"))
            }

            fn visit_i64<E>(self, value: i64) -> Result<Self::Value, E>
            where
                E: serde::de::Error,
            {
                if value < 0 {
                    return Err(E::custom("ante cannot be negative"));
                }
                self.visit_u64(value as u64)
            }

            fn visit_str<E>(self, value: &str) -> Result<Self::Value, E>
            where
                E: serde::de::Error,
            {
                Ante::from_name(value)
                    .or_else(|| value.parse::<u32>().ok().map(Ante))
                    .ok_or_else(|| E::custom(format!("invalid ante {value}")))
            }
        }

        deserializer.deserialize_any(AnteVisitor)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_ante_base() {
        assert_eq!(Ante::Zero.base(), 100.0);
        assert_eq!(Ante::Eight.base(), 50_000.0);
    }

    #[test]
    fn test_endless_ante_base() {
        assert_eq!(Ante::new(9).base(), 110_000.0);
        assert_eq!(Ante::new(10).base(), 560_000.0);
        assert_eq!(Ante::new(11).base(), 7_200_000.0);
        assert_eq!(Ante::new(12).base(), 300_000_000.0);
        assert_eq!(Ante::new(13).base(), 47_000_000_000.0);
    }

    #[test]
    fn test_endless_ante_base_does_not_saturate_usize() {
        // These all exceed `u32::MAX`; 20 and above also exceed 64-bit
        // `usize`, demonstrating the old integer return could not
        // represent them.
        for (ante, expected) in [
            (15u32, 7.7e16f64),
            (20, 4.3e43),
            (30, 2.1e149),
            (38, 4.5e288),
        ] {
            let value = Ante::new(ante).base();
            assert!(value.is_finite(), "ante {ante} should be finite");
            assert!(
                value > 1e15,
                "ante {ante} must exceed integer-scale scoring"
            );
            let relative = (value / expected - 1.0).abs();
            assert!(
                relative < 1e-6,
                "ante {ante}: {value:e} not within tolerance of {expected:e}"
            );
        }
        // From ante 20 the target no longer fits in a 64-bit `usize` at all;
        // this is the exact saturation the old `usize` return hit.
        assert!(Ante::new(20).base() > usize::MAX as f64);
        assert!(Ante::new(38).base() > usize::MAX as f64);
    }

    #[test]
    fn test_endless_ante_base_is_monotonic() {
        let mut previous = 0.0;
        for ante in 0..=38 {
            let value = Ante::new(ante).base();
            assert!(value.is_finite(), "ante {ante} should be finite");
            assert!(
                value > previous,
                "ante {ante} ({value:e}) should exceed {previous:e}"
            );
            previous = value;
        }
    }

    #[test]
    fn test_endless_ante_base_overflow_is_infinity() {
        // From ante 39 the formula exceeds `f64::MAX`. The documented
        // behavior is explicit infinity, never a saturated integer.
        assert_eq!(Ante::new(39).base(), f64::INFINITY);
        assert_eq!(Ante::new(100).base(), f64::INFINITY);
    }

    #[test]
    fn test_ante_next_stops_at_max() {
        assert_eq!(Ante::Zero.next(Ante::Eight), Some(Ante::One));
        assert_eq!(Ante::Eight.next(Ante::Eight), None);
        assert_eq!(Ante::Eight.next(Ante::new(12)), Some(Ante::new(9)));
        assert_eq!(Ante::new(12).next(Ante::new(12)), None);
    }

    #[test]
    fn test_ante_prev_and_try_from() {
        assert_eq!(Ante::Zero.prev(), None);
        assert_eq!(Ante::Eight.prev(), Some(Ante::Seven));
        assert_eq!(Ante::try_from(9usize), Ok(Ante::new(9)));
        assert_eq!(Ante::try_from(usize::MAX), Err(()));
    }

    #[cfg(feature = "serde")]
    #[test]
    fn test_ante_serde_backwards_compatible() {
        assert_eq!(
            serde_json::from_str::<Ante>("\"Eight\"").unwrap(),
            Ante::Eight
        );
        assert_eq!(serde_json::from_str::<Ante>("9").unwrap(), Ante::new(9));
        assert_eq!(
            serde_json::from_str::<Ante>("\"11\"").unwrap(),
            Ante::new(11)
        );
        assert_eq!(serde_json::to_string(&Ante::Eight).unwrap(), "\"Eight\"");
        assert_eq!(serde_json::to_string(&Ante::new(9)).unwrap(), "9");
    }
}
