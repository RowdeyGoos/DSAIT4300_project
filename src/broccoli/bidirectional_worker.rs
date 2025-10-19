use crate::broccoli::{
    trees::{
        decision_tree::DecisionTree,
        bidirectional_enumerator::BidirectionalEnumerator,
    },
    environments::environment::Interval,
    evaluators::evaluator::Evaluator,
    enumeration_direction::CurrentDirection,
};
use std::sync::{Arc, Mutex};

/// Result from bidirectional parallel enumeration
pub struct BidirectionalEnumerationResult {
    pub best_tree: Option<DecisionTree>,
    pub best_score: Option<f64>,
    pub total_trees_evaluated: usize,
    pub worker_results: Vec<WorkerResult>,
}

/// Result from evaluating trees in one direction
pub struct WorkerResult {
    pub best_tree: Option<DecisionTree>,
    pub best_score: Option<f64>,
    pub trees_evaluated: usize,
    pub direction: CurrentDirection,
}

/// Runs bidirectional parallel enumeration using synchronized tree pairs.
/// 
/// Architecture:
/// - Single BidirectionalEnumerator returns pairs of trees (one LTH, one HTL)
/// - Each pair is evaluated in parallel using rayon::join
/// - Both evaluated trees inform threshold reasoning for next iteration
/// - Natural convergence when both directions exhausted
/// 
/// # Arguments
/// * `maximize` - If true, higher scores are better (CartPole). If false, lower scores are better (MountainCar, Pendulum).
pub fn run_bidirectional_enumeration<F>(
    max_depth: u32,
    max_num_predicate_nodes: u32,
    increment_steps: Vec<f64>,
    state_ranges: Vec<Interval>,
    num_actions: u32,
    use_predicate_reasoning: bool,
    evaluator_factory: F,
    maximize: bool,
) -> BidirectionalEnumerationResult 
where
    F: Fn() -> Box<dyn Evaluator> + Send + Sync + 'static,
{
    println!("Starting bidirectional parallel enumeration...");
    println!("  Architecture: BidirectionalEnumerator with synchronized tree pairs");
    println!("  Optimization goal: {}", if maximize { "MAXIMIZE score" } else { "MINIMIZE score" });
    
    // Create the bidirectional enumerator
    let mut enumerator = BidirectionalEnumerator::new(
        max_depth,
        max_num_predicate_nodes,
        increment_steps,
        state_ranges,
        num_actions,
        use_predicate_reasoning,
    );
    
    // Track best results overall and per direction
    let mut best_tree: Option<DecisionTree> = None;
    let mut best_score: Option<f64> = None;
    
    let mut lth_best_tree: Option<DecisionTree> = None;
    let mut lth_best_score: Option<f64> = None;
    let mut lth_trees_evaluated = 0;
    
    let mut htl_best_tree: Option<DecisionTree> = None;
    let mut htl_best_score: Option<f64> = None;
    let mut htl_trees_evaluated = 0;
    
    let mut pair_num = 0;
    const MAX_PAIRS: u32 = 0;
    // Track thresholds evaluated for verification
    let mut lth_thresholds_by_feature: std::collections::HashMap<usize, Vec<f64>> = std::collections::HashMap::new();
    let mut htl_thresholds_by_feature: std::collections::HashMap<usize, Vec<f64>> = std::collections::HashMap::new();
    
    // Create evaluators once and reuse them (so they can track best score for early stopping)
    // Wrap in Arc<Mutex<>> to allow thread-safe sharing in rayon::join
    let lth_evaluator = Arc::new(Mutex::new(evaluator_factory()));
    let htl_evaluator = Arc::new(Mutex::new(evaluator_factory()));
    
    // Main enumeration loop
    while let Ok(tree_pair) = enumerator.next_tree_pair() {
        pair_num += 1;
        
        // Clone trees for parallel evaluation
        let lth_tree = tree_pair.lth_tree.clone();
        let htl_tree = tree_pair.htl_tree.clone();
        
        // Track which thresholds are being evaluated AND log them per pair
        use crate::broccoli::trees::decision_tree::Node;
        if pair_num <= MAX_PAIRS {
            println!("\n╔══════════════════════════════════════════════════════════╗");
            println!("║  PAIR {:2}                                                 ║", pair_num);
            println!("╚══════════════════════════════════════════════════════════╝");
        }
        
        // Extract LTH thresholds
        let mut lth_threshold_str = String::new();
        for node in lth_tree.get_nodes() {
            if let Node::Predicate { feature_id, threshold } = node {
                if !lth_threshold_str.is_empty() {
                    lth_threshold_str.push_str(", ");
                }
                lth_threshold_str.push_str(&format!("f{}={:.3}", feature_id, threshold));
                lth_thresholds_by_feature.entry(*feature_id)
                    .or_insert_with(Vec::new)
                    .push(*threshold);
            }
        }
        if lth_threshold_str.is_empty() {
            lth_threshold_str = "[LEAF ONLY]".to_string();
        }
        
        // Extract HTL thresholds
        let mut htl_threshold_str = String::new();
        for node in htl_tree.get_nodes() {
            if let Node::Predicate { feature_id, threshold } = node {
                if !htl_threshold_str.is_empty() {
                    htl_threshold_str.push_str(", ");
                }
                htl_threshold_str.push_str(&format!("f{}={:.3}", feature_id, threshold));
                htl_thresholds_by_feature.entry(*feature_id)
                    .or_insert_with(Vec::new)
                    .push(*threshold);
            }
        }
        if htl_threshold_str.is_empty() {
            htl_threshold_str = "[LEAF ONLY]".to_string();
        }
        
        if pair_num <= MAX_PAIRS {
            println!("  LTH Tree: {}", lth_threshold_str);
            println!("  HTL Tree: {}", htl_threshold_str);
        }
        
        // Evaluate BOTH trees in parallel using rayon::join
        // Clone Arc references for each thread
        let lth_eval = Arc::clone(&lth_evaluator);
        let htl_eval = Arc::clone(&htl_evaluator);
        
        let ((lth_evaluated, lth_score_result), (htl_evaluated, htl_score_result)) = rayon::join(
            || {
                let mut eval = lth_eval.lock().unwrap();
                eval.evaluate(lth_tree)
            },
            || {
                let mut eval = htl_eval.lock().unwrap();
                eval.evaluate(htl_tree)
            },
        );
        
        // Process LowToHigh result
        lth_trees_evaluated += 1;
        let lth_dist_str = if let Some(dist) = lth_evaluated.get_threshold_distances().first().and_then(|x| *x) {
            format!("{:.3}", dist)
        } else {
            "None".to_string()
        };
        
        if let Ok(lth_score) = lth_score_result {
            if pair_num <= MAX_PAIRS {
                println!("  LTH: score={:.2}, threshold_dist={}", lth_score, lth_dist_str);
            }
            
            // Check if this is a new best based on maximize/minimize mode
            let is_better = if maximize {
                lth_best_score.is_none() || lth_score > lth_best_score.unwrap()
            } else {
                lth_best_score.is_none() || lth_score < lth_best_score.unwrap()
            };
            
            if is_better {
                lth_best_score = Some(lth_score);
                lth_best_tree = Some(lth_evaluated.clone());

                if pair_num <= MAX_PAIRS {
                    println!("       ✓ NEW LTH BEST!");
                }
            }
            
            // Update overall best
            let is_global_better = if maximize {
                best_score.is_none() || lth_score > best_score.unwrap()
            } else {
                best_score.is_none() || lth_score < best_score.unwrap()
            };
            
            if is_global_better {
                best_score = Some(lth_score);
                best_tree = Some(lth_evaluated.clone());
                
                if pair_num <= MAX_PAIRS {
                    println!("       ★ NEW GLOBAL BEST!");
                }
                
                // CRITICAL FIX: Share GLOBAL best score with BOTH evaluators for early stopping
                // Only register when it's a GLOBAL best, not just a per-worker best
                lth_evaluator.lock().unwrap().register_new_best_score(lth_score);
                htl_evaluator.lock().unwrap().register_new_best_score(lth_score);
                if pair_num <= MAX_PAIRS {
                    println!("       → Registered best score with both evaluators for early stopping");
                }
            }
        } else {
            if pair_num <= MAX_PAIRS {
                println!("  LTH: FAILED, threshold_dist={}", lth_dist_str);
            }
        }
        
        // Process HighToLow result
        htl_trees_evaluated += 1;
        let htl_dist_str = if let Some(dist) = htl_evaluated.get_threshold_distances().first().and_then(|x| *x) {
            format!("{:.3}", dist)
        } else {
            "None".to_string()
        };
        
        if let Ok(htl_score) = htl_score_result {
            if pair_num <= MAX_PAIRS {
                println!("  HTL: score={:.2}, threshold_dist={}", htl_score, htl_dist_str);
            }
            
            // Check if this is a new best based on maximize/minimize mode
            let is_better = if maximize {
                htl_best_score.is_none() || htl_score > htl_best_score.unwrap()
            } else {
                htl_best_score.is_none() || htl_score < htl_best_score.unwrap()
            };
            
            if is_better {
                htl_best_score = Some(htl_score);
                htl_best_tree = Some(htl_evaluated.clone());
                
                if pair_num <= MAX_PAIRS {
                    println!("       ✓ NEW HTL BEST!");
                }
            }
            
            // Update overall best
            let is_global_better = if maximize {
                best_score.is_none() || htl_score > best_score.unwrap()
            } else {
                best_score.is_none() || htl_score < best_score.unwrap()
            };
            
            if is_global_better {
                best_score = Some(htl_score);
                best_tree = Some(htl_evaluated.clone());
                
                if pair_num <= MAX_PAIRS {
                    println!("       ★ NEW GLOBAL BEST!");
                }
                
                // CRITICAL FIX: Share GLOBAL best score with BOTH evaluators for early stopping
                // Only register when it's a GLOBAL best, not just a per-worker best
                lth_evaluator.lock().unwrap().register_new_best_score(htl_score);
                htl_evaluator.lock().unwrap().register_new_best_score(htl_score);
                if pair_num <= MAX_PAIRS {
                    println!("       → Registered best score with both evaluators for early stopping");
                }
            }
        } else {
            if pair_num <= MAX_PAIRS {
                println!("  HTL: FAILED, threshold_dist={}", htl_dist_str);
            }
        }
        
        // Apply threshold reasoning with BOTH evaluated trees
        if use_predicate_reasoning {
            enumerator.apply_threshold_reasoning_bidirectional(
                &lth_evaluated,
                &htl_evaluated,
            );
        }
    }
    
    println!("Bidirectional enumeration complete!");
    println!("  Total tree pairs evaluated: {}", pair_num);
    println!("  LTH trees: {}", lth_trees_evaluated);
    println!("  HTL trees: {}", htl_trees_evaluated);
    
    // Print threshold analysis
    println!("\n  === LowToHigh Threshold Analysis ===");
    for (feature_id, thresholds) in lth_thresholds_by_feature.iter() {
        let mut sorted = thresholds.clone();
        sorted.sort_by(|a, b| a.partial_cmp(b).unwrap());
        sorted.dedup(); // Remove duplicates
        println!("    Feature {}: {} unique thresholds evaluated", feature_id, sorted.len());
        if sorted.len() <= MAX_PAIRS.try_into().unwrap() {
            println!("      Thresholds: {:?}", sorted);
        } else {
            println!("      Range: [{:.3}, {:.3}]", sorted[0], sorted[sorted.len()-1]);
        }
    }
    
    println!("\n  === HighToLow Threshold Analysis ===");
    for (feature_id, thresholds) in htl_thresholds_by_feature.iter() {
        let mut sorted = thresholds.clone();
        sorted.sort_by(|a, b| a.partial_cmp(b).unwrap());
        sorted.dedup(); // Remove duplicates
        println!("    Feature {}: {} unique thresholds evaluated", feature_id, sorted.len());
        if sorted.len() <= MAX_PAIRS.try_into().unwrap() {
            println!("      Thresholds: {:?}", sorted);
        } else {
            println!("      Range: [{:.3}, {:.3}]", sorted[0], sorted[sorted.len()-1]);
        }
    }
    
    // Build worker results
    let worker_results = vec![
        WorkerResult {
            best_tree: lth_best_tree,
            best_score: lth_best_score,
            trees_evaluated: lth_trees_evaluated,
            direction: CurrentDirection::LowToHigh,
        },
        WorkerResult {
            best_tree: htl_best_tree,
            best_score: htl_best_score,
            trees_evaluated: htl_trees_evaluated,
            direction: CurrentDirection::HighToLow,
        },
    ];
    
    BidirectionalEnumerationResult {
        best_tree,
        best_score,
        total_trees_evaluated: lth_trees_evaluated + htl_trees_evaluated,
        worker_results,
    }
}
