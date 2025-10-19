use crate::broccoli::{
    broccoli_helper_functions::broccoli_is_integer,
    enumeration_direction::CurrentDirection,
    environments::environment::Interval,
    trees::{
        decision_tree::{DecisionTree, Node, ThresholdMode},
        simple_tree_enumerator::SimpleTreeEnumerator,
        simple_tree_from_template_enumerator::SimpleNode,
    },
};

/// A pair of trees - one for LowToHigh direction, one for HighToLow
#[derive(Clone)]
pub struct TreePair {
    pub lth_tree: DecisionTree,
    pub htl_tree: DecisionTree,
}

/// Bidirectional enumerator that returns pairs of trees for synchronized parallel evaluation.
/// 
/// Architecture (adapted from DecisionTreeEnumerator):
/// - Two independent SimpleTreeEnumerators (one LTH, one HTL)
/// - Each returns Vec<SimpleNode> which we convert to DecisionTree
/// - Both trees evaluated in parallel by caller
/// - Threshold reasoning applied to both trees simultaneously
/// - Natural convergence when both exhausted
pub struct BidirectionalEnumerator {
    // Separate enumerators for each direction (like having 2 DecisionTreeEnumerators)
    lth_enumerator: SimpleTreeEnumerator,
    htl_enumerator: SimpleTreeEnumerator,
    
    // Configuration for tree conversion (copied from DecisionTreeEnumerator)
    increment_steps: Vec<f64>,
    offsets: Vec<f64>,
    
    // Statistics
    trees_generated: usize,
}

impl BidirectionalEnumerator {
    pub fn new(
        max_depth: u32,
        max_num_predicate_nodes: u32,
        increment_steps: Vec<f64>,
        state_ranges: Vec<Interval>,
        num_actions: u32,
        use_predicate_reasoning: bool,
    ) -> Self {
        // Compute max_num_increments
        let max_num_increments: Vec<u32> = state_ranges
            .iter()
            .enumerate()
            .map(|(i, interval)| compute_num_increments(interval.length(), increment_steps[i]))
            .collect();
        
        // Create two independent SimpleTreeEnumerators
        // They will enumerate the same tree structures but with different threshold orders
        let lth_enumerator = SimpleTreeEnumerator::new(
            max_depth,
            max_num_predicate_nodes,
            num_actions,
            max_num_increments.clone(),
            use_predicate_reasoning,
            CurrentDirection::LowToHigh,
        );
        
        let htl_enumerator = SimpleTreeEnumerator::new(
            max_depth,
            max_num_predicate_nodes,
            num_actions,
            max_num_increments,
            use_predicate_reasoning,
            CurrentDirection::HighToLow,
        );
        
        // Extract offsets
        let offsets: Vec<f64> = state_ranges.iter().map(|interval| interval.min).collect();
        
        Self {
            lth_enumerator,
            htl_enumerator,
            increment_steps,
            offsets,
            trees_generated: 0,
        }
    }
    
    /// Get the next pair of trees (one LTH, one HTL).
    /// Both trees have the same structure but different threshold values.
    /// Returns Err(()) when both enumerators are exhausted.
    pub fn next_tree_pair(&mut self) -> Result<TreePair, ()> {
        // Get next tree from each enumerator (returns Vec<SimpleNode>)
        let lth_simple_nodes = self.lth_enumerator.next_tree();
        let htl_simple_nodes = self.htl_enumerator.next_tree();
        
        // Check if both are exhausted
        match (lth_simple_nodes, htl_simple_nodes) {
            (Ok(lth_nodes), Ok(htl_nodes)) => {
                // Both have trees - convert Vec<SimpleNode> to DecisionTree
                let lth_tree = self.convert_simple_nodes_to_decision_tree(&lth_nodes, ThresholdMode::TrackMinimum);
                let htl_tree = self.convert_simple_nodes_to_decision_tree(&htl_nodes, ThresholdMode::TrackMaximum);
                
                self.trees_generated += 2;
                
                Ok(TreePair { lth_tree, htl_tree })
            },
            (Err(()), Err(())) => {
                // Both exhausted - we're done
                Err(())
            },
            (Ok(_), Err(())) | (Err(()), Ok(_)) => {
                // One exhausted but not the other - this can happen when convergence bounds
                // narrow to impossible states (lower > upper) causing one direction to fail.
                // Terminate gracefully instead of infinite recursion.
                // This is expected behavior when bidirectional convergence eliminates one direction's search space.
                println!("One direction exhausted while the other is not. Terminating bidirectional enumeration.");
                Err(())
            }
        }
    }
    
    /// Apply threshold reasoning using results from BOTH evaluated trees.
    /// This implements cross-direction bounds narrowing where each direction
    /// narrows the other's search space based on discovered bounds.
    pub fn apply_threshold_reasoning_bidirectional(
        &mut self,
        lth_tree: &DecisionTree,
        htl_tree: &DecisionTree,
    ) {
        // STEP 1: Update convergence bounds based on discovered threshold distances
        self.update_convergence_bounds_from_evaluations(lth_tree, htl_tree);
        
        // STEP 2: Extract and apply threshold reasoning suggestions
        let lth_suggestions = self.extract_threshold_suggestions(lth_tree, CurrentDirection::LowToHigh);
        self.lth_enumerator.apply_next_increment_suggestions(&lth_suggestions);
        
        let htl_suggestions = self.extract_threshold_suggestions(htl_tree, CurrentDirection::HighToLow);
        self.htl_enumerator.apply_next_increment_suggestions(&htl_suggestions);
    }
    
    /// Update convergence bounds based on threshold distances discovered during evaluation.
    /// LTH min bounds → narrow HTL's lower bound (don't go below where LTH found min states)
    /// HTL max bounds → narrow LTH's upper bound (don't go above where HTL found max states)
    fn update_convergence_bounds_from_evaluations(
        &mut self,
        lth_tree: &DecisionTree,
        htl_tree: &DecisionTree,
    ) {
        for (idx, node) in lth_tree.get_nodes().iter().enumerate() {
            if let Node::Predicate { feature_id, .. } = node {
                // LTH found minimum state → update HTL's lower bound
                if let Some(lth_min_distance) = lth_tree.get_threshold_distances()[idx] {
                    if lth_min_distance >= self.offsets[*feature_id] {
                        let min_increment = compute_next_increment(
                            lth_min_distance,
                            self.increment_steps[*feature_id],
                            self.offsets[*feature_id]
                        );
                        
                        // HTL shouldn't go below this (LTH already explored lower region)
                        // Add 1 because LTH already tested min_increment itself
                        self.htl_enumerator.update_convergence_bounds(
                            *feature_id, 
                            Some(min_increment + 1),  // Narrow lower bound (exclude min_increment itself)
                            None
                        );
                    }
                }
                
                // HTL found maximum state → update LTH's upper bound
                if let Some(htl_max_distance) = htl_tree.get_threshold_distances()[idx] {
                    if htl_max_distance >= self.offsets[*feature_id] {
                        let max_increment = compute_next_increment(
                            htl_max_distance,
                            self.increment_steps[*feature_id],
                            self.offsets[*feature_id]
                        );
                        
                        // LTH shouldn't go above this (HTL already explored higher region)
                        // Subtract 1 because HTL already tested max_increment itself
                        if max_increment > 0 {
                            self.lth_enumerator.update_convergence_bounds(
                                *feature_id, 
                                None,
                                Some(max_increment - 1)  // Narrow upper bound (exclude max_increment itself)
                            );
                        }
                    }
                }
            }
        }
    }
    
    /// Get the total number of trees generated (both directions combined)
    pub fn num_trees_generated(&self) -> usize {
        self.trees_generated
    }
    
    /// Convert Vec<SimpleNode> to DecisionTree with the specified threshold mode
    fn convert_simple_nodes_to_decision_tree(&self, simple_nodes: &[SimpleNode], threshold_mode: ThresholdMode) -> DecisionTree {
        let nodes: Vec<Node> = simple_nodes
            .iter()
            .map(|n| match *n {
                SimpleNode::Unassigned => Node::Null,
                SimpleNode::Leaf { action } => Node::Leaf {
                    action: action as usize,
                },
                SimpleNode::Predicate {
                    feature_id,
                    num_increments,
                    ..
                } => Node::Predicate {
                    feature_id: feature_id as usize,
                    threshold: self.offsets[feature_id as usize]
                        + (num_increments as f64) * self.increment_steps[feature_id as usize],
                },
                SimpleNode::Invalid => unreachable!(),
            })
            .collect();
        
        DecisionTree::new_with_mode(nodes, threshold_mode)
    }
    
    /// Extract threshold suggestions from an evaluated tree.
    /// Bounds narrowing is handled separately via update_convergence_bounds
    fn extract_threshold_suggestions(&self, decision_tree: &DecisionTree, direction: CurrentDirection) -> Vec<Option<u32>> {
        decision_tree
            .get_threshold_distances()
            .iter()
            .enumerate()
            .map(|(idx, threshold_distance_opt)| {
                if let Some(threshold_distance) = threshold_distance_opt {
                    if let Node::Predicate { feature_id, threshold, .. } = decision_tree.get_nodes()[idx] {
                        // Direction-aware increment selection
                        match direction {
                            CurrentDirection::LowToHigh => {
                                // Compute increments with BOTH threshold and threshold_distance (for precision)
                                let next_increment1 = compute_next_increment(
                                    threshold,
                                    self.increment_steps[feature_id],
                                    self.offsets[feature_id],
                                );

                                let next_increment2 = compute_next_increment(
                                    *threshold_distance,
                                    self.increment_steps[feature_id],
                                    self.offsets[feature_id],
                                );
                                
                                // Take maximum for forward jump
                                Some(next_increment1.max(next_increment2))
                            }
                            CurrentDirection::HighToLow => {
                                // Compute decrement target
                                let decrement_target = compute_next_decrement(
                                    *threshold_distance,
                                    self.increment_steps[feature_id],
                                    self.offsets[feature_id],
                                );
                                Some(decrement_target)
                            }
                        }
                    } else {
                        None
                    }
                } else {
                    None
                }
            })
            .collect()
    }
}

// Helper functions

fn compute_num_increments(interval_length: f64, increment_value: f64) -> u32 {
    assert!(interval_length > increment_value);
    let k = interval_length / increment_value;
    if broccoli_is_integer(k) {
        k.round() as u32 - 1
    } else {
        k.floor() as u32
    }
}

fn compute_next_increment(threshold_distance: f64, increment_value: f64, offset: f64) -> u32 {
    assert!(threshold_distance >= offset);
    let k = (threshold_distance - offset) / increment_value;
    if broccoli_is_integer(k) {
        k.round() as u32 + 1
    } else {
        k.ceil() as u32
    }
}

fn compute_next_decrement(threshold_distance: f64, increment_value: f64, offset: f64) -> u32 {
    // For HighToLow: compute the increment number to jump DOWN to
    // threshold_distance is the MAXIMUM state value that went RIGHT (state < threshold)
    // We want the threshold at this exact value because at this threshold:
    // - Current: state < threshold (goes RIGHT)
    // - New: state >= threshold (goes LEFT) - behavior change point
    let k = (threshold_distance - offset) / increment_value;
    if broccoli_is_integer(k) {
        // Exactly on a grid point - use this increment
        k.round().max(0.0) as u32
    } else {
        // Round down to get the threshold at or below the distance
        k.floor().max(0.0) as u32
    }
}
