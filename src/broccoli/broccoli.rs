use std::time::Duration;

use crate::broccoli::trees::decision_tree_enumerator::DecisionTreeEnumerator;

use super::{
    evaluators::evaluator::Evaluator,
    evaluators::environment_evaluator_maximise_iterations::EnvironmentEvaluatorMaximiseIterations,
    evaluators::environment_evaluator_minimise_iterations::EnvironmentEvaluatorMinimiseIterations,
    environments::environment::Environment,
    trees::decision_tree::DecisionTree,
    enumeration_direction::{EnumerationDirection, CurrentDirection},
    bidirectional_worker::run_bidirectional_enumeration,
};

pub struct Broccoli {}

pub struct BroccoliOutput {
    pub decision_tree: Option<DecisionTree>,
    pub score: Option<f64>,
    pub runtime: Duration,
    pub num_trees_considered: usize,
    pub num_environment_calls: usize,
}

impl BroccoliOutput {
    pub fn print_basic_stats(&self) {
        println!("Runtime: {:.2?}", self.runtime);
        println!(
            "Num explicitly considered trees: {}",
            self.num_trees_considered
        );
        println!("Num environment calls: {}", self.num_environment_calls);

        if let Some(score) = self.score {
            println!("Score: {}", score);
            println!("Tree:\n{}", self.decision_tree.clone().unwrap());
        } else {
            println!("No tree found.");
        }
    }
}


const MAX_PAIRS: u32 = 50;
//predicate generator

impl Broccoli {
    pub fn compute_decision_tree(
        decision_tree_depth: u32,
        num_predicate_nodes: u32,
        mut evaluator: Box<dyn Evaluator>,
        predicate_increments: &[f64],
        use_predicate_reasoning: bool,
        enumeration_direction: EnumerationDirection,
    ) -> BroccoliOutput {
        assert!(evaluator.environment_info().num_features() == predicate_increments.len());

        println!("Starting broccoli...");

        // Sequential enumeration
        let mut trees_with_unused_nodes = 0;

        let time_tracker = std::time::Instant::now();
        let current_direction = enumeration_direction.get_current_direction(0);
        let current_direction_for_logging = current_direction.clone();
        let mut enumerator = DecisionTreeEnumerator::new(
            decision_tree_depth,
            num_predicate_nodes,
            //2_u32.pow(decision_tree_depth) - 1,
            predicate_increments.to_vec(),
            evaluator.environment_info().ranges(),
            evaluator.environment_info().num_actions() as u32,
            use_predicate_reasoning,
            current_direction,
        );

        let mut best_score: Option<f64> = None;
        let mut best_tree: Option<DecisionTree> = None;

        // Track thresholds evaluated for verification
        let mut thresholds_by_feature: std::collections::HashMap<usize, Vec<f64>> = std::collections::HashMap::new();

        let mut tree_num = 0;
        while let Ok(decision_tree) = enumerator.next_tree() {
            tree_num += 1;
            
            // Track which thresholds are being evaluated
            for node in decision_tree.get_nodes() {
                if let crate::broccoli::trees::decision_tree::Node::Predicate { feature_id, threshold } = node {
                    thresholds_by_feature.entry(*feature_id)
                        .or_insert_with(Vec::new)
                        .push(*threshold);
                }
            }
            
            let threshold_str = decision_tree.get_nodes()
                .iter()
                .enumerate()
                .filter_map(|(idx, node)| {
                    if let crate::broccoli::trees::decision_tree::Node::Predicate { feature_id, threshold } = node {
                        Some(format!("n{}:f{}={:.2}", idx, feature_id, threshold))
                    } else {
                        None
                    }
                })
                .collect::<Vec<_>>()
                .join(", ");
            
            let direction_label = match current_direction_for_logging {
                CurrentDirection::LowToHigh => "LTH",
                CurrentDirection::HighToLow => "HTL",
            };
            
            if tree_num <= MAX_PAIRS {
                if !threshold_str.is_empty() {
                    println!("\n  ========== {} Tree {}: [{}] ==========", direction_label, tree_num, threshold_str);
                } else {
                    println!("\n  ========== {} Tree {}: [LEAF ONLY] ==========", direction_label, tree_num);
                }
            }
            
            let (decision_tree_with_info, new_score) = evaluator.evaluate(decision_tree);

            if let Ok(new_value) = new_score {
                best_score = Some(new_value);
                best_tree = Some(decision_tree_with_info.clone());
                evaluator.register_new_best_score(new_value);
                println!(
                    "...{} [{} nodes] ({:.2?})",
                    new_value,
                    decision_tree_with_info.num_predicate_nodes(),
                    time_tracker.elapsed()
                );
            }

            let mut num_unused_nodes = 0;
            for i in 0..decision_tree_with_info.get_nodes().len() {
                if decision_tree_with_info.get_nodes()[i].is_predicate()
                    && decision_tree_with_info.get_frequencies()[i] == 0
                {
                    num_unused_nodes += 1;
                }
            }

            if num_unused_nodes > 0 {
                trees_with_unused_nodes += 1;
                //println!("un: {}", decision_tree_with_info);
            }

            if use_predicate_reasoning {
                enumerator.apply_threshold_reasoning(&decision_tree_with_info);
            }
        }

        println!("Trees with unused nodes: {}", trees_with_unused_nodes);
        
        // Print threshold analysis
        let direction_label = match current_direction_for_logging {
            CurrentDirection::LowToHigh => "LowToHigh",
            CurrentDirection::HighToLow => "HighToLow",
        };
        println!("\n  === {} Threshold Analysis ===", direction_label);
        for (feature_id, thresholds) in thresholds_by_feature.iter() {
            let mut sorted = thresholds.clone();
            sorted.sort_by(|a, b| a.partial_cmp(b).unwrap());
            sorted.dedup(); // Remove duplicates
            println!("    Feature {}: {} unique thresholds evaluated", feature_id, sorted.len());
            if sorted.len() <= 20 {
                println!("      Thresholds: {:?}", sorted);
            } else {
                println!("      Range: [{:.3}, {:.3}]", sorted[0], sorted[sorted.len()-1]);
            }
        }

        BroccoliOutput {
            decision_tree: best_tree,
            score: best_score,
            runtime: time_tracker.elapsed(),
            num_trees_considered: enumerator.num_trees_generated(),
            num_environment_calls: evaluator.num_environment_calls(),
        }
    }
    
    /// Compute decision tree with parallel bidirectional enumeration using MaximiseIterations evaluator.
    /// 
    /// This is the proper way to use parallel mode - it accepts the raw components needed to
    /// create evaluators in each worker thread.
    pub fn compute_decision_tree_parallel_maximise_iterations<E: Environment + Send + Sync + Clone + 'static>(
        decision_tree_depth: u32,
        num_predicate_nodes: u32,
        environment: E,
        initial_states: Vec<Vec<f64>>,
        num_iterations: u32,
        predicate_increments: &[f64],
        use_predicate_reasoning: bool,
    ) -> BroccoliOutput {
        println!("Starting broccoli with parallel bidirectional enumeration (MaximiseIterations)...");
        
        let time_tracker = std::time::Instant::now();
        let env_info = environment.environment_info();
        
        // Create evaluator factory that clones the environment for each worker
        let env_clone = environment.clone();
        let states_clone = initial_states.clone();
        let evaluator_factory = move || {
            Box::new(EnvironmentEvaluatorMaximiseIterations::new(
                env_clone.clone(),
                &states_clone,
                num_iterations,
            )) as Box<dyn Evaluator>
        };
        
        let result = run_bidirectional_enumeration(
            decision_tree_depth,
            num_predicate_nodes,
            predicate_increments.to_vec(),
            env_info.ranges(),
            env_info.num_actions() as u32,
            use_predicate_reasoning,
            evaluator_factory,
            true, // maximize = true for MaximiseIterations
        );
        
        println!("Bidirectional enumeration complete!");
        println!("Total trees evaluated: {}", result.total_trees_evaluated);
        
        BroccoliOutput {
            decision_tree: result.best_tree,
            score: result.best_score,
            runtime: time_tracker.elapsed(),
            num_trees_considered: result.total_trees_evaluated,
            num_environment_calls: 0, // TODO: Aggregate from workers
        }
    }
    
    /// Compute decision tree with parallel bidirectional enumeration using MinimiseIterations evaluator.
    pub fn compute_decision_tree_parallel_minimise_iterations<E: Environment + Send + Sync + Clone + 'static>(
        decision_tree_depth: u32,
        num_predicate_nodes: u32,
        environment: E,
        initial_states: Vec<Vec<f64>>,
        max_num_states: u32,
        predicate_increments: &[f64],
        use_predicate_reasoning: bool,
    ) -> BroccoliOutput {
        println!("Starting broccoli with parallel bidirectional enumeration (MinimiseIterations)...");
        
        let time_tracker = std::time::Instant::now();
        let env_info = environment.environment_info();
        
        // Create evaluator factory that clones the environment for each worker
        let env_clone = environment.clone();
        let states_clone = initial_states.clone();
        let evaluator_factory = move || {
            Box::new(EnvironmentEvaluatorMinimiseIterations::new(
                env_clone.clone(),
                &states_clone,
                max_num_states,
            )) as Box<dyn Evaluator>
        };
        
        let result = run_bidirectional_enumeration(
            decision_tree_depth,
            num_predicate_nodes,
            predicate_increments.to_vec(),
            env_info.ranges(),
            env_info.num_actions() as u32,
            use_predicate_reasoning,
            evaluator_factory,
            false, // maximize = false for MinimiseIterations
        );
        
        println!("Bidirectional enumeration complete!");
        println!("Total trees evaluated: {}", result.total_trees_evaluated);
        
        BroccoliOutput {
            decision_tree: result.best_tree,
            score: result.best_score,
            runtime: time_tracker.elapsed(),
            num_trees_considered: result.total_trees_evaluated,
            num_environment_calls: 0, // TODO: Aggregate from workers
        }
    }
}
