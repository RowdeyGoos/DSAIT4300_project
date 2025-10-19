/// Enumeration strategy for tree-based planning search
#[derive(Clone, Debug, PartialEq)]
pub enum EnumerationDirection {
    /// Enumerate from lowest increment values to highest (default behavior)
    LowToHigh,
    
    /// Enumerate from highest increment values to lowest
    HighToLow,
    
    /// Alternate between low-to-high and high-to-low for each tree
    Alternating,
    
    /// Run bidirectional parallel enumeration with exactly 2 threads
    /// - Thread 1: LowToHigh (0 → max)
    /// - Thread 2: HighToLow (max → 0)
    Parallel,
}

/// Current direction being used during enumeration
#[derive(Clone, Debug, PartialEq)]
pub enum CurrentDirection {
    LowToHigh,
    HighToLow,
}

impl Default for EnumerationDirection {
    fn default() -> Self {
        EnumerationDirection::LowToHigh
    }
}

impl EnumerationDirection {
    pub fn is_parallel(&self) -> bool {
        matches!(self, EnumerationDirection::Parallel)
    }

    pub fn get_current_direction(&self, tree_count: usize) -> CurrentDirection {
        match self {
            EnumerationDirection::LowToHigh => CurrentDirection::LowToHigh,
            EnumerationDirection::HighToLow => CurrentDirection::HighToLow,
            EnumerationDirection::Alternating => {
                if tree_count % 2 == 0 {
                    CurrentDirection::LowToHigh
                } else {
                    CurrentDirection::HighToLow
                }
            },
            EnumerationDirection::Parallel => CurrentDirection::LowToHigh,
        }
    }
}
