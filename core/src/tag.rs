use crate::rank::HandRank;
pub use balatro_types::Tag;

/// A banked tag plus the per-instance data some tags carry.
///
/// The only tag with data today is Orbital: the client stores the poker hand
/// shown on the tag in `ability.orbital_hand`. Keeping it on the instance (as
/// opposed to a single `Game.orbital_hand`) means multiple Orbital tags with
/// different targets can coexist and Double can duplicate one faithfully.
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[derive(Debug, Clone, Copy, Eq, PartialEq, PartialOrd, Ord, Hash)]
pub struct TagInstance {
    pub tag: Tag,
    #[cfg_attr(feature = "serde", serde(default))]
    pub orbital_hand: Option<HandRank>,
}

impl TagInstance {
    pub fn new(tag: Tag) -> Self {
        Self {
            tag,
            orbital_hand: None,
        }
    }

    /// An Orbital tag with an explicit target hand. Other tags ignore the
    /// hand, but it is kept so generic duplication code can copy it.
    pub fn orbital(hand: HandRank) -> Self {
        Self {
            tag: Tag::Orbital,
            orbital_hand: Some(hand),
        }
    }

    pub fn with_orbital_hand(mut self, hand: HandRank) -> Self {
        self.orbital_hand = Some(hand);
        self
    }
}

impl From<Tag> for TagInstance {
    fn from(tag: Tag) -> Self {
        Self::new(tag)
    }
}
