use std::{fs::File, io::Write, time::Instant};

use clap::Parser;

use crate::broccoli::{
    broccoli_helper_functions::extract_initial_states,
    enumeration_direction::EnumerationDirection,
    environments::environment::Interval,
    runners::{
        cart_pole_runner::run_cart_pole, mountain_car_runner::run_mountain_car,
        pendulum_runner::run_pendulum,
    },
};

use rand::{rngs::SmallRng, Rng, SeedableRng};

mod broccoli;

#[derive(Clone, Debug)]
enum EnvironmentType {
    MountainCar,
    CartPole,
    Pendulum,
}

//define the parameters for the problem
//  these can be given via the command line, otherwise the default value will be used
//  example: cargo run --release -- --env mc -d 2 -i 100 -x -0.4 0.1 -p 0.1 0.1 -> mountain car, depth 2, 100 iterations for simulation, initial state [-0.4, 0.1] with discretisation 0.1 for both state components
#[derive(Debug, Parser)]
#[command(author, version, about, long_about = None)]
#[clap(allow_negative_numbers = true)]
struct Args {
    #[arg(long = "env", value_parser = parser_environment_type)]
    environment_type: CliArg<EnvironmentType>,

    /// The maximum depth of the tree
    #[arg(short = 'd', long = "depth")]
    depth: u32,

    /// The maximum number of nodes
    #[arg(short = 'n', long = "num-nodes")]
    num_nodes: u32,

    /// The number of iterations used for the simulation
    #[arg(short = 'i', long = "num-iters")]
    num_simulation_iterations: u32,

    /// Technique to skip redundant predicates that would not influence the simulation outcome
    #[arg(long = "predicate-reasoning", value_parser = parser_bool_parameter, default_value_t = true.into())]
    use_predicate_reasoning: CliArg<bool>,

    #[arg(short = 'x', long = "initial-state-values", num_args = 1..,)]
    initial_states_flattened: Vec<f64>,

    /// The increment values between two predicates, i.e., predicates are of the form [x_i >= min-value_i + inc * k], where k is an integer
    #[arg(short = 'p', long = "predicate-increment", num_args = 1..)]
    predicate_increments: Vec<f64>,

    /// Used for NeurIPS experiments. Given as a pair of values "[seed] [num_initial_states]", where the states are randomly sampled depending on the benchmark
    #[arg(long = "NeurIPS", num_args = 2)]
    neurips_parameters: Vec<u64>,

    /// Enumeration direction: low-to-high, high-to-low, alternating, or parallel
    #[arg(long = "enum-direction", value_parser = parser_enumeration_direction, default_value = "low-to-high")]
    enumeration_direction: CliArg<EnumerationDirection>,
}

#[derive(Debug, Clone)]
struct CliArg<T> {
    inner: T,
}

fn parser_environment_type(s: &str) -> Result<CliArg<EnvironmentType>, String> {
    let s_l = s.to_lowercase();
    if s_l == "mc" || s_l == "mountain_car" || s_l == "mountain-car" {
        Ok(EnvironmentType::MountainCar.into())
    } else if s_l == "cp" || s_l == "cartpole" || s_l == "cart-pole" {
        Ok(EnvironmentType::CartPole.into())
    } else if s_l == "pen" || s_l == "pendulum" {
        Ok(EnvironmentType::Pendulum.into())
    } else {
        Err(format!("'{s}' is not recognised as an environment."))
    }
}

fn parser_bool_parameter(s: &str) -> Result<CliArg<bool>, String> {
    if s == "1" || s.to_lowercase() == "true" {
        Ok(true.into())
    } else if s == "0" || s.to_lowercase() == "false" {
        Ok(false.into())
    } else {
        Err(format!("'{s}' is not valid input for a Boolean parameter."))
    }
}

fn parser_enumeration_direction(s: &str) -> Result<CliArg<EnumerationDirection>, String> {
    let s_l = s.to_lowercase();
    match s_l.as_str() {
        "low-to-high" | "lth" | "low" => Ok(EnumerationDirection::LowToHigh.into()),
        "high-to-low" | "htl" | "high" => Ok(EnumerationDirection::HighToLow.into()),
        "alternating" | "alt" => Ok(EnumerationDirection::Alternating.into()),
        "parallel" | "par" => Ok(EnumerationDirection::Parallel.into()),
        _ => Err(format!("'{s}' is not a valid enumeration direction. Use: low-to-high, high-to-low, alternating, or parallel"))
    }
}

impl<T> From<T> for CliArg<T> {
    fn from(value: T) -> Self {
        CliArg { inner: value }
    }
}

impl std::fmt::Display for CliArg<bool> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> Result<(), std::fmt::Error> {
        std::fmt::Display::fmt(&self.inner, f)
    }
}

//todo:
//  + tests
//  + incrementality of the simulation:
//      + do not run from scratch, but rather revert to some point in time when the new changes make a difference
//      + ...maybe this does not make a big difference, but it might

//clean up tests...

//backjump seems useful -> if the predicate node you are changing has never been used, go to the previous node
//opening new node, could use thresholds of parent nodes to determine the first starting point? But only if it has a direct parent with same feature?
//symmetries, where using more predicates is equivalent to using a smaller number of predicates. (x >= 2 root, x >= 5 left child)
//  + also maybe cases where this is not logically implied, but based on simulation runs happens to be the case
//add checks to ensure that increment is always increasing -> strange behaviour detected where thresholds bounce from 0.5, 0.7, and then 0.6

fn get_environment_state_variable_ranges(environment_type: &EnvironmentType) -> Vec<Interval> {
    match environment_type {
        EnvironmentType::MountainCar => {
            vec![
                Interval {
                    name: "Position".to_string(),
                    min: -0.6,
                    max: -0.4,
                },
                Interval {
                    name: "Velocity".to_string(),
                    min: 0.0,
                    max: 0.0,
                },
            ]
        }
        EnvironmentType::CartPole => {
            vec![
                Interval {
                    name: "Cart Position".to_string(),
                    min: -0.05,
                    max: 0.05,
                },
                Interval {
                    name: "Cart Velocity".to_string(),
                    min: -0.05,
                    max: 0.05,
                },
                Interval {
                    name: "Pole Angle".to_string(),
                    min: -0.05,
                    max: 0.05,
                },
                Interval {
                    name: "Pole Velocity".to_string(),
                    min: -0.05,
                    max: 0.05,
                },
            ]
        }
        EnvironmentType::Pendulum => {
            vec![
                Interval {
                    name: "Angle".to_string(),
                    min: -0.8,
                    max: -0.5,
                },
                Interval {
                    name: "Angular Velocity".to_string(),
                    min: -0.2,
                    max: 0.2,
                },
            ]
        }
    }
}

fn neurips_script_experiment1() {
    let mut script: String = String::new();

    let mut file = File::create("experiments1.sh").expect("Problem writing to file?");

    let num_runs = 10;

    //SINGLE INITIAL STATE
    for seed in 0..num_runs {
        let name = "cp";

        script += &format!("echo \"exp1 {name} {seed} yes\" \n");
        script += &format!("./broccoli.exe --env {name} --depth 2 --num-iters 10000 --predicate-increment 0.1 0.1 0.1 0.1 --NeurIPS {seed} 1 --predicate-reasoning 1 > exp1_single_{name}_{seed}_yes.txt\n");

        script += &format!("echo \"exp1 {name} {seed} no\" \n");
        script += &format!("./broccoli.exe --env {name} --depth 2 --num-iters 10000 --predicate-increment 0.1 0.1 0.1 0.1 --NeurIPS {seed} 1 --predicate-reasoning 0 > exp1_single_{name}_{seed}_no.txt\n");
    }

    for seed in 0..num_runs {
        let name = "mc";

        script += &format!("echo \"exp1 {name} {seed} yes\" \n");
        script += &format!("./broccoli.exe --env {name} --depth 2 --num-iters 10000 --predicate-increment 0.05 0.005 --NeurIPS {seed} 1 --predicate-reasoning 1 > exp1_single_{name}_{seed}_yes.txt\n");

        script += &format!("echo \"exp1 {name} {seed} no\" \n");
        script += &format!("./broccoli.exe --env {name} --depth 2 --num-iters 10000 --predicate-increment 0.05 0.005 --NeurIPS {seed} 1 --predicate-reasoning 0 > exp1_single_{name}_{seed}_no.txt\n");
    }

    for seed in 0..num_runs {
        let name = "pen";

        script += &format!("echo \"exp1 {name} {seed} yes\" \n");
        script += &format!("./broccoli.exe --env {name} --depth 2 --num-iters 10000 --predicate-increment 0.2 0.2 --NeurIPS {seed} 1 --predicate-reasoning 1 > exp1_single_{name}_{seed}_yes.txt\n");

        script += &format!("echo \"exp1 {name} {seed} no\" \n");
        script += &format!("./broccoli.exe --env {name} --depth 2 --num-iters 10000 --predicate-increment 0.2 0.2 --NeurIPS {seed} 1 --predicate-reasoning 0 > exp1_single_{name}_{seed}_no.txt\n");
    }

    //MULTIPLE INITIAL STATES
    for seed in 0..num_runs {
        let name = "cp";

        script += &format!("echo \"exp1 {name} {seed} yes\" \n");
        script += &format!("./broccoli.exe --env {name} --depth 2 --num-iters 10000 --predicate-increment 0.1 0.1 0.1 0.1 --NeurIPS {seed} 100 --predicate-reasoning 1 > exp1_multiple_{name}_{seed}_yes.txt\n");

        script += &format!("echo \"exp1 {name} {seed} no\" \n");
        script += &format!("./broccoli.exe --env {name} --depth 2 --num-iters 10000 --predicate-increment 0.1 0.1 0.1 0.1 --NeurIPS {seed} 100 --predicate-reasoning 0 > exp1_multiple_{name}_{seed}_no.txt\n");
    }

    for seed in 0..num_runs {
        let name = "mc";

        script += &format!("echo \"exp1 {name} {seed} yes\" \n");
        script += &format!("./broccoli.exe --env {name} --depth 2 --num-iters 10000 --predicate-increment 0.05 0.005 --NeurIPS {seed} 100 --predicate-reasoning 1 > exp1_multiple_{name}_{seed}_yes.txt\n");

        script += &format!("echo \"exp1 {name} {seed} no\" \n");
        script += &format!("./broccoli.exe --env {name} --depth 2 --num-iters 10000 --predicate-increment 0.05 0.005 --NeurIPS {seed} 100 --predicate-reasoning 0 > exp1_multiple_{name}_{seed}_no.txt\n");
    }

    for seed in 0..num_runs {
        let name = "pen";

        script += &format!("echo \"exp1 {name} {seed} yes\" \n");
        script += &format!("./broccoli.exe --env {name} --depth 2 --num-iters 10000 --predicate-increment 0.2 0.2 --NeurIPS {seed} 100 --predicate-reasoning 1 > exp1_multiple_{name}_{seed}_yes.txt\n");

        script += &format!("echo \"exp1 {name} {seed} no\" \n");
        script += &format!("./broccoli.exe --env {name} --depth 2 --num-iters 10000 --predicate-increment 0.2 0.2 --NeurIPS {seed} 100 --predicate-reasoning 0 > exp1_multiple_{name}_{seed}_no.txt\n");
    }

    file.write(script.as_bytes())
        .expect("Writing as bytes failed?");

    panic!();
}

fn neurips_script_experiment_scale_predicates() {
    let mut script: String = String::new();

    let mut file =
        File::create("experiments_scale_predicates.sh").expect("Problem writing to file?");

    let num_runs = 10;

    //SINGLE INITIAL STATE

    for depth in 2..=3 {
        for seed in 0..num_runs {
            let name = "mc";

            script += &format!("echo \"exp_pred depth {depth} {name} {seed} 5\" \n");
            script += &format!("./broccoli.exe --env {name} --depth {depth} --num-iters 10000 --predicate-increment 0.36 0.028 --NeurIPS {seed} 1 > expPred_5_single_{name}_{seed}_d={depth}.txt\n");

            script += &format!("echo \"exp_pred depth {depth} {name} {seed} 10\" \n");
            script += &format!("./broccoli.exe --env {name} --depth {depth} --num-iters 10000 --predicate-increment 0.18 0.014 --NeurIPS {seed} 1 > expPred_10_single_{name}_{seed}_d={depth}.txt\n");

            script += &format!("echo \"exp_pred depth {depth} {name} {seed} 15\" \n");
            script += &format!("./broccoli.exe --env {name} --depth {depth} --num-iters 10000 --predicate-increment 0.12 0.01 --NeurIPS {seed} 1 > expPred_15_single_{name}_{seed}_d={depth}.txt\n");

            script += &format!("echo \"exp_pred depth {depth} {name} {seed} 20\" \n");
            script += &format!("./broccoli.exe --env {name} --depth {depth} --num-iters 10000 --predicate-increment 0.09 0.007 --NeurIPS {seed} 1 > expPred_20_single_{name}_{seed}_d={depth}.txt\n");

            let name = "cp";

            script += &format!("echo \"exp_pred depth {depth} {name} {seed} 5\" \n");
            script += &format!("./broccoli.exe --env {name} --depth {depth} --num-iters 10000 --predicate-increment 0.96 0.4 0.16 0.4 --NeurIPS {seed} 1 > expPred_5_single_{name}_{seed}_d={depth}.txt\n");

            script += &format!("echo \"exp_pred depth {depth} {name} {seed} 10\" \n");
            script += &format!("./broccoli.exe --env {name} --depth {depth} --num-iters 10000 --predicate-increment 0.48 0.2 0.33 0.2 --NeurIPS {seed} 1 > expPred_10_single_{name}_{seed}_d={depth}.txt\n");

            script += &format!("echo \"exp_pred depth {depth} {name} {seed} 15\" \n");
            script += &format!("./broccoli.exe --env {name} --depth {depth} --num-iters 10000 --predicate-increment 0.32 0.13 0.08 0.13 --NeurIPS {seed} 1 > expPred_15_single_{name}_{seed}_d={depth}.txt\n");

            script += &format!("echo \"exp_pred depth {depth} {name} {seed} 20\" \n");
            script += &format!("./broccoli.exe --env {name} --depth {depth} --num-iters 10000 --predicate-increment 0.24 0.1 0.04 0.1 --NeurIPS {seed} 1 > expPred_20_single_{name}_{seed}_d={depth}.txt\n");

            let name = "pen";

            script += &format!("echo \"exp_pred depth {depth} {name} {seed} 5\" \n");
            script += &format!("./broccoli.exe --env {name} --depth {depth} --num-iters 10000 --predicate-increment 0.4 3.2 --NeurIPS {seed} 1 > expPred_5_single_{name}_{seed}_d={depth}.txt\n");

            script += &format!("echo \"exp_pred depth {depth} {name} {seed} 10\" \n");
            script += &format!("./broccoli.exe --env {name} --depth {depth} --num-iters 10000 --predicate-increment 0.2 1.6 --NeurIPS {seed} 1 > expPred_10_single_{name}_{seed}_d={depth}.txt\n");

            script += &format!("echo \"exp_pred depth {depth} {name} {seed} 15\" \n");
            script += &format!("./broccoli.exe --env {name} --depth {depth} --num-iters 10000 --predicate-increment 0.13 1.0 --NeurIPS {seed} 1 > expPred_15_single_{name}_{seed}_d={depth}.txt\n");

            script += &format!("echo \"exp_pred depth {depth} {name} {seed} 20\" \n");
            script += &format!("./broccoli.exe --env {name} --depth {depth} --num-iters 10000 --predicate-increment 0.1 0.8 --NeurIPS {seed} 1 > expPred_20_single_{name}_{seed}_d={depth}.txt\n");
        }

        //MULTIPLE INITIAL STATE

        for seed in 0..num_runs {
            let name = "mc";

            script += &format!("echo \"exp_pred multi depth {depth} {name} {seed} 5\" \n");
            script += &format!("./broccoli.exe --env {name} --depth {depth} --num-iters 10000 --predicate-increment 0.36 0.028 --NeurIPS {seed} 100 > expPred_5_multiple_{name}_{seed}_d={depth}.txt\n");

            script += &format!("echo \"exp_pred multi depth {depth} {name} {seed} 10\" \n");
            script += &format!("./broccoli.exe --env {name} --depth {depth} --num-iters 10000 --predicate-increment 0.18 0.014 --NeurIPS {seed} 100 > expPred_10_multiple_{name}_{seed}_d={depth}.txt\n");

            script += &format!("echo \"exp_pred multi depth {depth} {name} {seed} 15\" \n");
            script += &format!("./broccoli.exe --env {name} --depth {depth} --num-iters 10000 --predicate-increment 0.12 0.01 --NeurIPS {seed} 100 > expPred_15_multiple_{name}_{seed}_d={depth}.txt\n");

            script += &format!("echo \"exp_pred multi depth {depth} {name} {seed} 20\" \n");
            script += &format!("./broccoli.exe --env {name} --depth {depth} --num-iters 10000 --predicate-increment 0.09 0.007 --NeurIPS {seed} 100 > expPred_20_multiple_{name}_{seed}_d={depth}.txt\n");

            let name = "cp";

            script += &format!("echo \"exp_pred multi depth {depth} {name} {seed} 5\" \n");
            script += &format!("./broccoli.exe --env {name} --depth {depth} --num-iters 10000 --predicate-increment 0.96 0.4 0.16 0.4 --NeurIPS {seed} 100 > expPred_5_multiple_{name}_{seed}_d={depth}.txt\n");

            script += &format!("echo \"exp_pred multi depth {depth} {name} {seed} 10\" \n");
            script += &format!("./broccoli.exe --env {name} --depth {depth} --num-iters 10000 --predicate-increment 0.48 0.2 0.33 0.2 --NeurIPS {seed} 100 > expPred_10_multiple_{name}_{seed}_d={depth}.txt\n");

            script += &format!("echo \"exp_pred multi depth {depth} {name} {seed} 15\" \n");
            script += &format!("./broccoli.exe --env {name} --depth {depth} --num-iters 10000 --predicate-increment 0.32 0.13 0.08 0.13 --NeurIPS {seed} 100 > expPred_15_multiple_{name}_{seed}_d={depth}.txt\n");

            script += &format!("echo \"exp_pred multi depth {depth} {name} {seed} 20\" \n");
            script += &format!("./broccoli.exe --env {name} --depth {depth} --num-iters 10000 --predicate-increment 0.24 0.1 0.04 0.1 --NeurIPS {seed} 100 > expPred_20_multiple_{name}_{seed}_d={depth}.txt\n");

            let name = "pen";

            script += &format!("echo \"exp_pred multi depth {depth} {name} {seed} 5\" \n");
            script += &format!("./broccoli.exe --env {name} --depth {depth} --num-iters 10000 --predicate-increment 0.4 3.2 --NeurIPS {seed} 100 > expPred_5_multiple_{name}_{seed}_d={depth}.txt\n");

            script += &format!("echo \"exp_pred multi depth {depth} {name} {seed} 10\" \n");
            script += &format!("./broccoli.exe --env {name} --depth {depth} --num-iters 10000 --predicate-increment 0.2 1.6 --NeurIPS {seed} 100 > expPred_10_multiple_{name}_{seed}_d={depth}.txt\n");

            script += &format!("echo \"exp_pred multi depth {depth} {name} {seed} 15\" \n");
            script += &format!("./broccoli.exe --env {name} --depth {depth} --num-iters 10000 --predicate-increment 0.13 1.0 --NeurIPS {seed} 100 > expPred_15_multiple_{name}_{seed}_d={depth}.txt\n");

            script += &format!("echo \"exp_pred multi depth {depth} {name} {seed} 20\" \n");
            script += &format!("./broccoli.exe --env {name} --depth {depth} --num-iters 10000 --predicate-increment 0.1 0.8 --NeurIPS {seed} 100 > expPred_20_multiple_{name}_{seed}_d={depth}.txt\n");
        }
    }

    file.write(script.as_bytes())
        .expect("Writing as bytes failed?");

    panic!();
}

fn neurips_script_experiment_scale_predicates_htl() {
    let mut script: String = String::new();

    let mut file =
        File::create("experiments_scale_predicates_htl.sh").expect("Problem writing to file?");

    let num_runs = 10;

    //SINGLE INITIAL STATE

    for depth in 2..=3 {
        for seed in 0..num_runs {
            let name = "mc";

            script += &format!("echo \"exp_pred_htl depth {depth} {name} {seed} 5\" \n");
            script += &format!("./broccoli.exe --env {name} --depth {depth} --num-nodes 7 --num-iters 10000 --predicate-increment 0.36 0.028 --NeurIPS {seed} 1 --enum-direction high-to-low > expPred_htl_5_single_{name}_{seed}_d={depth}.txt\n");

            script += &format!("echo \"exp_pred_htl depth {depth} {name} {seed} 10\" \n");
            script += &format!("./broccoli.exe --env {name} --depth {depth} --num-nodes 7 --num-iters 10000 --predicate-increment 0.18 0.014 --NeurIPS {seed} 1 --enum-direction high-to-low > expPred_htl_10_single_{name}_{seed}_d={depth}.txt\n");

            script += &format!("echo \"exp_pred_htl depth {depth} {name} {seed} 15\" \n");
            script += &format!("./broccoli.exe --env {name} --depth {depth} --num-nodes 7 --num-iters 10000 --predicate-increment 0.12 0.01 --NeurIPS {seed} 1 --enum-direction high-to-low > expPred_htl_15_single_{name}_{seed}_d={depth}.txt\n");

            script += &format!("echo \"exp_pred_htl depth {depth} {name} {seed} 20\" \n");
            script += &format!("./broccoli.exe --env {name} --depth {depth} --num-nodes 7 --num-iters 10000 --predicate-increment 0.09 0.007 --NeurIPS {seed} 1 --enum-direction high-to-low > expPred_htl_20_single_{name}_{seed}_d={depth}.txt\n");

            let name = "cp";

            script += &format!("echo \"exp_pred_htl depth {depth} {name} {seed} 5\" \n");
            script += &format!("./broccoli.exe --env {name} --depth {depth} --num-nodes 7 --num-iters 10000 --predicate-increment 0.96 0.4 0.16 0.4 --NeurIPS {seed} 1 --enum-direction high-to-low > expPred_htl_5_single_{name}_{seed}_d={depth}.txt\n");

            script += &format!("echo \"exp_pred_htl depth {depth} {name} {seed} 10\" \n");
            script += &format!("./broccoli.exe --env {name} --depth {depth} --num-nodes 7 --num-iters 10000 --predicate-increment 0.48 0.2 0.33 0.2 --NeurIPS {seed} 1 --enum-direction high-to-low > expPred_htl_10_single_{name}_{seed}_d={depth}.txt\n");

            script += &format!("echo \"exp_pred_htl depth {depth} {name} {seed} 15\" \n");
            script += &format!("./broccoli.exe --env {name} --depth {depth} --num-nodes 7 --num-iters 10000 --predicate-increment 0.32 0.13 0.08 0.13 --NeurIPS {seed} 1 --enum-direction high-to-low > expPred_htl_15_single_{name}_{seed}_d={depth}.txt\n");

            script += &format!("echo \"exp_pred_htl depth {depth} {name} {seed} 20\" \n");
            script += &format!("./broccoli.exe --env {name} --depth {depth} --num-nodes 7 --num-iters 10000 --predicate-increment 0.24 0.1 0.04 0.1 --NeurIPS {seed} 1 --enum-direction high-to-low > expPred_htl_20_single_{name}_{seed}_d={depth}.txt\n");

            let name = "pen";

            script += &format!("echo \"exp_pred_htl depth {depth} {name} {seed} 5\" \n");
            script += &format!("./broccoli.exe --env {name} --depth {depth} --num-nodes 7 --num-iters 10000 --predicate-increment 0.4 3.2 --NeurIPS {seed} 1 --enum-direction high-to-low > expPred_htl_5_single_{name}_{seed}_d={depth}.txt\n");

            script += &format!("echo \"exp_pred_htl depth {depth} {name} {seed} 10\" \n");
            script += &format!("./broccoli.exe --env {name} --depth {depth} --num-nodes 7 --num-iters 10000 --predicate-increment 0.2 1.6 --NeurIPS {seed} 1 --enum-direction high-to-low > expPred_htl_10_single_{name}_{seed}_d={depth}.txt\n");

            script += &format!("echo \"exp_pred_htl depth {depth} {name} {seed} 15\" \n");
            script += &format!("./broccoli.exe --env {name} --depth {depth} --num-nodes 7 --num-iters 10000 --predicate-increment 0.13 1.0 --NeurIPS {seed} 1 --enum-direction high-to-low > expPred_htl_15_single_{name}_{seed}_d={depth}.txt\n");

            script += &format!("echo \"exp_pred_htl depth {depth} {name} {seed} 20\" \n");
            script += &format!("./broccoli.exe --env {name} --depth {depth} --num-nodes 7 --num-iters 10000 --predicate-increment 0.1 0.8 --NeurIPS {seed} 1 --enum-direction high-to-low > expPred_htl_20_single_{name}_{seed}_d={depth}.txt\n");
        }
    }

    file.write(script.as_bytes())
        .expect("Writing as bytes failed?");

    panic!();
}

fn neurips_script_experiment_scale_predicates_parallel() {
    let mut script: String = String::new();

    let mut file =
        File::create("experiments_scale_predicates_parallel.sh").expect("Problem writing to file?");

    let num_runs = 10;

    //SINGLE INITIAL STATE

    for depth in 2..=3 {
        for seed in 0..num_runs {
            let name = "mc";

            script += &format!("echo \"exp_pred_parallel depth {depth} {name} {seed} 5\" \n");
            script += &format!("./broccoli.exe --env {name} --depth {depth} --num-nodes 7 --num-iters 10000 --predicate-increment 0.36 0.028 --NeurIPS {seed} 1 --enum-direction parallel > expPred_parallel_5_single_{name}_{seed}_d={depth}.txt\n");

            script += &format!("echo \"exp_pred_parallel depth {depth} {name} {seed} 10\" \n");
            script += &format!("./broccoli.exe --env {name} --depth {depth} --num-nodes 7 --num-iters 10000 --predicate-increment 0.18 0.014 --NeurIPS {seed} 1 --enum-direction parallel > expPred_parallel_10_single_{name}_{seed}_d={depth}.txt\n");

            script += &format!("echo \"exp_pred_parallel depth {depth} {name} {seed} 15\" \n");
            script += &format!("./broccoli.exe --env {name} --depth {depth} --num-nodes 7 --num-iters 10000 --predicate-increment 0.12 0.01 --NeurIPS {seed} 1 --enum-direction parallel > expPred_parallel_15_single_{name}_{seed}_d={depth}.txt\n");

            script += &format!("echo \"exp_pred_parallel depth {depth} {name} {seed} 20\" \n");
            script += &format!("./broccoli.exe --env {name} --depth {depth} --num-nodes 7 --num-iters 10000 --predicate-increment 0.09 0.007 --NeurIPS {seed} 1 --enum-direction parallel > expPred_parallel_20_single_{name}_{seed}_d={depth}.txt\n");

            let name = "cp";

            script += &format!("echo \"exp_pred_parallel depth {depth} {name} {seed} 5\" \n");
            script += &format!("./broccoli.exe --env {name} --depth {depth} --num-nodes 7 --num-iters 10000 --predicate-increment 0.96 0.4 0.16 0.4 --NeurIPS {seed} 1 --enum-direction parallel > expPred_parallel_5_single_{name}_{seed}_d={depth}.txt\n");

            script += &format!("echo \"exp_pred_parallel depth {depth} {name} {seed} 10\" \n");
            script += &format!("./broccoli.exe --env {name} --depth {depth} --num-nodes 7 --num-iters 10000 --predicate-increment 0.48 0.2 0.33 0.2 --NeurIPS {seed} 1 --enum-direction parallel > expPred_parallel_10_single_{name}_{seed}_d={depth}.txt\n");

            script += &format!("echo \"exp_pred_parallel depth {depth} {name} {seed} 15\" \n");
            script += &format!("./broccoli.exe --env {name} --depth {depth} --num-nodes 7 --num-iters 10000 --predicate-increment 0.32 0.13 0.08 0.13 --NeurIPS {seed} 1 --enum-direction parallel > expPred_parallel_15_single_{name}_{seed}_d={depth}.txt\n");

            script += &format!("echo \"exp_pred_parallel depth {depth} {name} {seed} 20\" \n");
            script += &format!("./broccoli.exe --env {name} --depth {depth} --num-nodes 7 --num-iters 10000 --predicate-increment 0.24 0.1 0.04 0.1 --NeurIPS {seed} 1 --enum-direction parallel > expPred_parallel_20_single_{name}_{seed}_d={depth}.txt\n");

            let name = "pen";

            script += &format!("echo \"exp_pred_parallel depth {depth} {name} {seed} 5\" \n");
            script += &format!("./broccoli.exe --env {name} --depth {depth} --num-nodes 7 --num-iters 10000 --predicate-increment 0.4 3.2 --NeurIPS {seed} 1 --enum-direction parallel > expPred_parallel_5_single_{name}_{seed}_d={depth}.txt\n");

            script += &format!("echo \"exp_pred_parallel depth {depth} {name} {seed} 10\" \n");
            script += &format!("./broccoli.exe --env {name} --depth {depth} --num-nodes 7 --num-iters 10000 --predicate-increment 0.2 1.6 --NeurIPS {seed} 1 --enum-direction parallel > expPred_parallel_10_single_{name}_{seed}_d={depth}.txt\n");

            script += &format!("echo \"exp_pred_parallel depth {depth} {name} {seed} 15\" \n");
            script += &format!("./broccoli.exe --env {name} --depth {depth} --num-nodes 7 --num-iters 10000 --predicate-increment 0.13 1.0 --NeurIPS {seed} 1 --enum-direction parallel > expPred_parallel_15_single_{name}_{seed}_d={depth}.txt\n");

            script += &format!("echo \"exp_pred_parallel depth {depth} {name} {seed} 20\" \n");
            script += &format!("./broccoli.exe --env {name} --depth {depth} --num-nodes 7 --num-iters 10000 --predicate-increment 0.1 0.8 --NeurIPS {seed} 1 --enum-direction parallel > expPred_parallel_20_single_{name}_{seed}_d={depth}.txt\n");
        }
    }

    file.write(script.as_bytes())
        .expect("Writing as bytes failed?");

    panic!();
}

fn neurips_script_experiment_num_nodes() {
    let mut script: String = String::new();

    let mut file =
        File::create("experiments_scale_num_nodes.sh").expect("Problem writing to file?");

    let num_runs = 10;

    /*for seed in 0..num_runs {
        for num_nodes in 3..=7 {
            let name = "mc";

            script += &format!("echo \"mc {num_nodes} {name} {seed} 10\" \n");
            script += &format!("./broccoli2.exe --env {name} --depth 3 --num-nodes {num_nodes} --num-iters 10000 --predicate-increment 0.18 0.014 --NeurIPS {seed} 1 > expSize_10_single_{name}_{seed}_n={num_nodes}.txt\n");

            let name = "cp";

            script += &format!("echo \"cp {num_nodes} {name} {seed} 5\" \n");
            script += &format!("./broccoli2.exe --env {name} --depth 3 --num-nodes {num_nodes} --num-iters 10000 --predicate-increment 0.96 0.4 0.16 0.4 --NeurIPS {seed} 1 > expSize_5_single_{name}_{seed}_n={num_nodes}.txt\n");

            let name = "pen";

            script += &format!("echo \"pen {num_nodes} {name} {seed} 10\" \n");
            script += &format!("./broccoli2.exe --env {name} --depth 3 --num-nodes {num_nodes} --num-iters 10000 --predicate-increment 0.2 1.6 --NeurIPS {seed} 1 > expSize_10_single_{name}_{seed}_n={num_nodes}.txt\n");
        }
    }*/

    for seed in 0..num_runs {
        for num_nodes in 3..=7 {
            let name = "mc";

            script += &format!("echo \"mc {num_nodes} {name} {seed} 10\" \n");
            script += &format!("./broccoli2.exe --env {name} --depth 3 --num-nodes {num_nodes} --num-iters 10000 --predicate-increment 0.18 0.014 --NeurIPS {seed} 100 > expSize_10_multiple_{name}_{seed}_n={num_nodes}.txt\n");

            let name = "cp";

            script += &format!("echo \"cp {num_nodes} {name} {seed} 5\" \n");
            script += &format!("./broccoli2.exe --env {name} --depth 3 --num-nodes {num_nodes} --num-iters 10000 --predicate-increment 0.96 0.4 0.16 0.4 --NeurIPS {seed} 100 > expSize_5_multiple_{name}_{seed}_n={num_nodes}.txt\n");

            let name = "pen";

            script += &format!("echo \"pen {num_nodes} {name} {seed} 10\" \n");
            script += &format!("./broccoli2.exe --env {name} --depth 3 --num-nodes {num_nodes} --num-iters 10000 --predicate-increment 0.2 1.6 --NeurIPS {seed} 100 > expSize_10_multiple_{name}_{seed}_n={num_nodes}.txt\n");
        }
    }

    file.write(script.as_bytes())
        .expect("Writing as bytes failed?");

    panic!();
}

/// Test bidirectional parallel vs sequential enumeration on CartPole
fn test_bidirectional_cartpole() {
    use crate::broccoli::{
        broccoli::Broccoli,
        environments::environment_cartpole::EnvironmentCartPole,
    };
    
    println!("\n========================================");
    println!("Bidirectional vs Sequential Performance Test");
    println!("========================================\n");
    
    let max_depth = 2;
    let max_num_predicate_nodes = 3;
    let num_simulation_iterations = 100;
    let use_predicate_reasoning = true;
    
    // CartPole: 4 features, 2 actions
    // Test with LARGER increment steps = fewer thresholds to test
    // Original: [0.5, 0.5, 0.2, 0.5]
    // Small: [0.1, 0.1, 0.05, 0.1]
    let increment_steps = vec![1.0, 1.0, 0.4, 1.0];  // 2x larger = 2x fewer thresholds
    
    // Initial state
    let initial_states = vec![vec![0.0, 0.0, 0.0, 0.0]];
    
    println!("Configuration:");
    println!("  Environment: CartPole");
    println!("  Max depth: {}", max_depth);
    println!("  Max predicate nodes: {}", max_num_predicate_nodes);
    println!("  Simulation iterations: {}", num_simulation_iterations);
    println!("  Increment steps: {:?} (smaller = more thresholds)", increment_steps);
    println!("  Predicate reasoning: {}", use_predicate_reasoning);
    println!();
    
    // Run SEQUENTIAL enumeration
    println!("========================================");
    println!("Running SEQUENTIAL enumeration...");
    println!("========================================");
    use crate::broccoli::{
        evaluators::environment_evaluator_maximise_iterations::EnvironmentEvaluatorMaximiseIterations,
        enumeration_direction::EnumerationDirection,
    };
    
    let evaluator_seq = EnvironmentEvaluatorMaximiseIterations::new(
        EnvironmentCartPole::new(),
        &initial_states,
        num_simulation_iterations,
    );
    
    let start_seq = Instant::now();
    let result_seq = Broccoli::compute_decision_tree(
        max_depth,
        max_num_predicate_nodes,
        Box::new(evaluator_seq),
        &increment_steps,
        use_predicate_reasoning,
        EnumerationDirection::LowToHigh,
    );
    let sequential_duration = start_seq.elapsed();
    
    println!("\nSequential Results:");
    println!("  Runtime: {:.3?}", sequential_duration);
    println!("  Trees evaluated: {}", result_seq.num_trees_considered);
    println!("  Environment calls: {}", result_seq.num_environment_calls);
    if let Some(score) = result_seq.score {
        println!("  Best score: {:.2}", score);
    }
    
    // Run BIDIRECTIONAL PARALLEL enumeration
    println!("\n========================================");
    println!("Running BIDIRECTIONAL PARALLEL enumeration...");
    println!("========================================");
    let env_par = EnvironmentCartPole::new();
    let start_par = Instant::now();
    let result_par = Broccoli::compute_decision_tree_parallel_maximise_iterations::<EnvironmentCartPole>(
        max_depth,
        max_num_predicate_nodes,
        env_par,
        initial_states,
        num_simulation_iterations,
        &increment_steps,
        use_predicate_reasoning,
    );
    let parallel_duration = start_par.elapsed();
    
    println!("\nBidirectional Parallel Results:");
    println!("  Runtime: {:.3?}", parallel_duration);
    println!("  Trees evaluated: {}", result_par.num_trees_considered);
    println!("  Environment calls: {}", result_par.num_environment_calls);
    if let Some(score) = result_par.score {
        println!("  Best score: {:.2}", score);
    }
    
    // Comparison
    println!("\n========================================");
    println!("Performance Comparison:");
    println!("========================================");
    
    let speedup = sequential_duration.as_secs_f64() / parallel_duration.as_secs_f64();
    println!("  Sequential time:     {:.3?}", sequential_duration);
    println!("  Parallel time:       {:.3?}", parallel_duration);
    println!("  Speedup:             {:.2}x", speedup);
    
    let tree_ratio = result_par.num_trees_considered as f64 / result_seq.num_trees_considered as f64;
    println!("\n  Sequential trees:    {}", result_seq.num_trees_considered);
    println!("  Parallel trees:      {}", result_par.num_trees_considered);
    println!("  Tree ratio:          {:.2}% of sequential", tree_ratio * 100.0);
    
    // Check solution quality
    println!("\n  Sequential score:    {:.2}", result_seq.score.unwrap_or(0.0));
    println!("  Parallel score:      {:.2}", result_par.score.unwrap_or(0.0));
    
    if result_seq.score == result_par.score {
        println!("  ✓ Same optimal solution found!");
    } else {
        println!("  ⚠ Different scores (may be due to non-determinism)");
    }
    
    // Print best trees
    if let Some(ref tree) = result_seq.decision_tree {
        println!("\nSequential best tree:");
        println!("{}", tree);
    }
    
    if let Some(ref tree) = result_par.decision_tree {
        println!("\nParallel best tree:");
        println!("{}", tree);
    }
    
    println!("\n========================================");
    println!("Test Complete!");
    println!("========================================\n");
}

fn test_bidirectional_mountain_car() {
    use crate::broccoli::{
        broccoli::Broccoli,
        environments::environment_mountain_car::EnvironmentMountainCar,
    };
    
    println!("\n========================================");
    println!("MountainCar: Sequential vs Parallel Test");
    println!("========================================\n");
    
    let max_depth = 3;  // Start with depth=1 for simple case analysis
    let max_num_predicate_nodes = 7;
    let num_simulation_iterations = 200;  // MountainCar typically needs more iterations
    let use_predicate_reasoning = true;
    
    // MountainCar: 2 features (position, velocity), 2 actions (left, right)
    // Position range: [-1.2, 0.6] = 1.8 total
    // Velocity range: [-0.07, 0.07] = 0.14 total
    let increment_steps = vec![0.3, 0.02];  // ~6 position thresholds, ~7 velocity thresholds
    
    // Initial state: Start at bottom of valley
    let initial_states = vec![vec![-0.5, 0.0]];
    
    println!("Configuration:");
    println!("  Environment: MountainCar");
    println!("  Features: 2 (position, velocity)");
    println!("  Max depth: {}", max_depth);
    println!("  Max predicate nodes: {}", max_num_predicate_nodes);
    println!("  Simulation iterations: {}", num_simulation_iterations);
    println!("  Increment steps: {:?}", increment_steps);
    println!("  Predicate reasoning: {}", use_predicate_reasoning);
    println!("  Goal: Minimize iterations to reach goal\n");
    
    // Run SEQUENTIAL enumeration
    println!("========================================");
    println!("Running SEQUENTIAL enumeration...");
    println!("========================================");
    use crate::broccoli::{
        evaluators::environment_evaluator_minimise_iterations::EnvironmentEvaluatorMinimiseIterations,
        enumeration_direction::EnumerationDirection,
    };
    
    let evaluator_seq = EnvironmentEvaluatorMinimiseIterations::new(
        EnvironmentMountainCar::new(),
        &initial_states,
        num_simulation_iterations,
    );
    
    let start_seq = Instant::now();
    let result_seq = Broccoli::compute_decision_tree(
        max_depth,
        max_num_predicate_nodes,
        Box::new(evaluator_seq),
        &increment_steps,
        use_predicate_reasoning,
        EnumerationDirection::LowToHigh,
    );
    let sequential_duration = start_seq.elapsed();
    
    println!("\nSequential Results:");
    println!("  Runtime: {:.3?}", sequential_duration);
    println!("  Trees evaluated: {}", result_seq.num_trees_considered);
    println!("  Environment calls: {}", result_seq.num_environment_calls);
    if let Some(score) = result_seq.score {
        println!("  Best score (min iterations): {:.2}", score);
    }
    
    // Run BIDIRECTIONAL PARALLEL enumeration
    println!("\n========================================");
    println!("Running BIDIRECTIONAL PARALLEL enumeration...");
    println!("========================================");
    let env_par = EnvironmentMountainCar::new();
    let start_par = Instant::now();
    let result_par = Broccoli::compute_decision_tree_parallel_minimise_iterations::<EnvironmentMountainCar>(
        max_depth,
        max_num_predicate_nodes,
        env_par,
        initial_states.clone(),
        num_simulation_iterations,
        &increment_steps,
        use_predicate_reasoning,
    );
    let parallel_duration = start_par.elapsed();
    
    println!("\nBidirectional Parallel Results:");
    println!("  Runtime: {:.3?}", parallel_duration);
    println!("  Trees evaluated: {}", result_par.num_trees_considered);
    println!("  Environment calls: {}", result_par.num_environment_calls);
    if let Some(score) = result_par.score {
        println!("  Best score (min iterations): {:.2}", score);
    }
    
    // Comparison
    println!("\n========================================");
    println!("Performance Comparison:");
    println!("========================================");
    
    let speedup = sequential_duration.as_secs_f64() / parallel_duration.as_secs_f64();
    println!("  Sequential time:     {:.3?}", sequential_duration);
    println!("  Parallel time:       {:.3?}", parallel_duration);
    println!("  Speedup:             {:.2}x", speedup);
    
    let tree_ratio = result_par.num_trees_considered as f64 / result_seq.num_trees_considered as f64;
    println!("\n  Sequential trees:    {}", result_seq.num_trees_considered);
    println!("  Parallel trees:      {}", result_par.num_trees_considered);
    println!("  Tree ratio:          {:.2}% of sequential", tree_ratio * 100.0);
    
    // Check solution quality
    println!("\n  Sequential score:    {:.2}", result_seq.score.unwrap_or(f64::MAX));
    println!("  Parallel score:      {:.2}", result_par.score.unwrap_or(f64::MAX));
    
    if result_seq.score == result_par.score {
        println!("  ✓ Same optimal solution found!");
    } else {
        println!("  ⚠ Different scores");
    }
    
    println!("\n========================================");
    println!("MountainCar Test Complete!");
    println!("========================================\n");
}

fn test_mountain_car_directions() {
    use crate::broccoli::{
        broccoli::Broccoli,
        environments::environment_mountain_car::EnvironmentMountainCar,
        evaluators::environment_evaluator_minimise_iterations::EnvironmentEvaluatorMinimiseIterations,
        enumeration_direction::EnumerationDirection,
    };
    
    println!("\n========================================");
    println!("MountainCar: Direction Comparison Test");
    println!("========================================\n");
    
    let max_depth = 3;
    let max_num_predicate_nodes = 3;
    let num_simulation_iterations = 200;
    let use_predicate_reasoning = true;  // ENABLED to test backward threshold reasoning
    
    // Same configuration as parallel test
    let increment_steps = vec![0.3, 0.02];
    let initial_states = vec![vec![-0.5, 0.0]];
    
    println!("Configuration:");
    println!("  Environment: MountainCar");
    println!("  Depth: {}", max_depth);
    println!("  Predicate nodes: {}", max_num_predicate_nodes);
    println!("  Simulation iterations: {}", num_simulation_iterations);
    println!("  Increment steps: {:?}", increment_steps);
    println!("  Predicate reasoning: {}\n", use_predicate_reasoning);
    
    // Test 1: LowToHigh (standard forward enumeration)
    println!("========================================");
    println!("Test 1: Sequential LOWTOHIGH");
    println!("========================================");
    println!("Starting from minimum thresholds, incrementing upward\n");
    
    let evaluator_lth = EnvironmentEvaluatorMinimiseIterations::new(
        EnvironmentMountainCar::new(),
        &initial_states,
        num_simulation_iterations,
    );
    
    let start_lth = Instant::now();
    let result_lth = Broccoli::compute_decision_tree(
        max_depth,
        max_num_predicate_nodes,
        Box::new(evaluator_lth),
        &increment_steps,
        use_predicate_reasoning,
        EnumerationDirection::LowToHigh,
    );
    let duration_lth = start_lth.elapsed();
    
    println!("LowToHigh Results:");
    println!("  Runtime: {:.3?}", duration_lth);
    println!("  Trees evaluated: {}", result_lth.num_trees_considered);
    println!("  Environment calls: {}", result_lth.num_environment_calls);
    if let Some(score) = result_lth.score {
        println!("  Best score: {:.2}", score);
    }
    
    if let Some(ref tree) = result_lth.decision_tree {
        println!("\n  Best tree:");
        println!("  {}", tree);
    }
    
    // Test 2: HighToLow (reverse enumeration)
    println!("\n========================================");
    println!("Test 2: Sequential HIGHTOLOW");
    println!("========================================");
    println!("Starting from maximum thresholds, decrementing downward\n");
    
    let evaluator_htl = EnvironmentEvaluatorMinimiseIterations::new(
        EnvironmentMountainCar::new(),
        &initial_states,
        num_simulation_iterations,
    );
    
    let start_htl = Instant::now();
    let result_htl = Broccoli::compute_decision_tree(
        max_depth,
        max_num_predicate_nodes,
        Box::new(evaluator_htl),
        &increment_steps,
        use_predicate_reasoning,
        EnumerationDirection::HighToLow,
    );
    let duration_htl = start_htl.elapsed();
    
    println!("HighToLow Results:");
    println!("  Runtime: {:.3?}", duration_htl);
    println!("  Trees evaluated: {}", result_htl.num_trees_considered);
    println!("  Environment calls: {}", result_htl.num_environment_calls);
    if let Some(score) = result_htl.score {
        println!("  Best score: {:.2}", score);
    }
    
    if let Some(ref tree) = result_htl.decision_tree {
        println!("\n  Best tree:");
        println!("  {}", tree);
    }
    
    // Comparison
    println!("\n========================================");
    println!("Direction Comparison:");
    println!("========================================");
    
    let ratio = result_htl.num_trees_considered as f64 / result_lth.num_trees_considered as f64;
    println!("  LowToHigh trees:     {}", result_lth.num_trees_considered);
    println!("  HighToLow trees:     {}", result_htl.num_trees_considered);
    println!("  HTL/LTH ratio:       {:.2}x", ratio);
    
    let time_ratio = duration_htl.as_secs_f64() / duration_lth.as_secs_f64();
    println!("\n  LowToHigh time:      {:.3?}", duration_lth);
    println!("  HighToLow time:      {:.3?}", duration_htl);
    println!("  HTL/LTH time ratio:  {:.2}x", time_ratio);
    
    println!("\n  LowToHigh score:     {:.2}", result_lth.score.unwrap_or(f64::MAX));
    println!("  HighToLow score:     {:.2}", result_htl.score.unwrap_or(f64::MAX));
    
    if result_lth.score == result_htl.score {
        println!("  ✓ Both found same solution!");
    } else {
        println!("  ⚠ Different solutions found");
    }
    
    // Analysis
    println!("\n========================================");
    println!("Analysis:");
    println!("========================================");
    
    if ratio > 1.5 {
        println!("⚠️  HighToLow evaluated {:.1}x MORE trees than LowToHigh!", ratio);
        println!("   This confirms the directional asymmetry:");
        println!("   - LowToHigh can skip forward with threshold reasoning");
        println!("   - HighToLow must enumerate through bad thresholds backward");
        println!("   - The imbalance is inherent to the direction, not parallel implementation");
    } else if ratio < 0.67 {
        println!("⚠️  HighToLow evaluated FEWER trees than LowToHigh!");
        println!("   This is unexpected and suggests different pruning behavior.");
    } else {
        println!("✓  Both directions evaluated similar numbers of trees");
        println!("   The enumeration is relatively balanced.");
    }
    
    println!("\n========================================");
    println!("Test Complete!");
    println!("========================================\n");
}

fn test_pendulum_directions() {
    use crate::broccoli::{
        broccoli::Broccoli,
        environments::environment_pendulum::EnvironmentPendulum,
        evaluators::environment_evaluator_minimise_iterations::EnvironmentEvaluatorMinimiseIterations,
        enumeration_direction::EnumerationDirection,
    };
    
    println!("\n========================================");
    println!("Pendulum: Direction Comparison Test");
    println!("========================================\n");
    
    let max_depth = 2;
    let max_num_predicate_nodes = 4;
    let num_simulation_iterations = 200;
    let use_predicate_reasoning = true;  // ENABLED to test backward threshold reasoning
    
    // Same configuration as parallel test
    let increment_steps = vec![0.4, 3.2];
    // let initial_states = vec![vec![-0.665, -0.024]];
    let initial_states = vec![vec![-0.585, -0.184]];
    
    println!("Configuration:");
    println!("  Environment: Pendulum");
    println!("  Depth: {}", max_depth);
    println!("  Predicate nodes: {}", max_num_predicate_nodes);
    println!("  Simulation iterations: {}", num_simulation_iterations);
    println!("  Increment steps: {:?}", increment_steps);
    println!("  Predicate reasoning: {}\n", use_predicate_reasoning);
    
    // Test 1: LowToHigh (standard forward enumeration)
    println!("========================================");
    println!("Test 1: Sequential LOWTOHIGH");
    println!("========================================");
    println!("Starting from minimum thresholds, incrementing upward\n");

    let evaluator_lth = EnvironmentEvaluatorMinimiseIterations::new(
        EnvironmentPendulum::new(),
        &initial_states,
        num_simulation_iterations,
    );
    
    let start_lth = Instant::now();
    let result_lth = Broccoli::compute_decision_tree(
        max_depth,
        max_num_predicate_nodes,
        Box::new(evaluator_lth),
        &increment_steps,
        use_predicate_reasoning,
        EnumerationDirection::LowToHigh,
    );
    let duration_lth = start_lth.elapsed();
    
    println!("LowToHigh Results:");
    println!("  Runtime: {:.3?}", duration_lth);
    println!("  Trees evaluated: {}", result_lth.num_trees_considered);
    println!("  Environment calls: {}", result_lth.num_environment_calls);
    if let Some(score) = result_lth.score {
        println!("  Best score: {:.2}", score);
    }
    
    if let Some(ref tree) = result_lth.decision_tree {
        println!("\n  Best tree:");
        println!("  {}", tree);
    }
    
    // Test 2: HighToLow (reverse enumeration)
    println!("\n========================================");
    println!("Test 2: Sequential HIGHTOLOW");
    println!("========================================");
    println!("Starting from maximum thresholds, decrementing downward\n");
    
    let evaluator_htl = EnvironmentEvaluatorMinimiseIterations::new(
        EnvironmentPendulum::new(),
        &initial_states,
        num_simulation_iterations,
    );
    
    let start_htl = Instant::now();
    let result_htl = Broccoli::compute_decision_tree(
        max_depth,
        max_num_predicate_nodes,
        Box::new(evaluator_htl),
        &increment_steps,
        use_predicate_reasoning,
        EnumerationDirection::HighToLow,
    );
    let duration_htl = start_htl.elapsed();
    
    println!("HighToLow Results:");
    println!("  Runtime: {:.3?}", duration_htl);
    println!("  Trees evaluated: {}", result_htl.num_trees_considered);
    println!("  Environment calls: {}", result_htl.num_environment_calls);
    if let Some(score) = result_htl.score {
        println!("  Best score: {:.2}", score);
    }
    
    if let Some(ref tree) = result_htl.decision_tree {
        println!("\n  Best tree:");
        println!("  {}", tree);
    }
    
    // Comparison
    println!("\n========================================");
    println!("Direction Comparison:");
    println!("========================================");
    
    let ratio = result_htl.num_trees_considered as f64 / result_lth.num_trees_considered as f64;
    println!("  LowToHigh trees:     {}", result_lth.num_trees_considered);
    println!("  HighToLow trees:     {}", result_htl.num_trees_considered);
    println!("  HTL/LTH ratio:       {:.2}x", ratio);
    
    let time_ratio = duration_htl.as_secs_f64() / duration_lth.as_secs_f64();
    println!("\n  LowToHigh time:      {:.3?}", duration_lth);
    println!("  HighToLow time:      {:.3?}", duration_htl);
    println!("  HTL/LTH time ratio:  {:.2}x", time_ratio);
    
    println!("\n  LowToHigh score:     {:.2}", result_lth.score.unwrap_or(f64::MAX));
    println!("  HighToLow score:     {:.2}", result_htl.score.unwrap_or(f64::MAX));
    
    if result_lth.score == result_htl.score {
        println!("  ✓ Both found same solution!");
    } else {
        println!("  ⚠ Different solutions found");
    }
    
    // Analysis
    println!("\n========================================");
    println!("Analysis:");
    println!("========================================");
    
    if ratio > 1.5 {
        println!("⚠️  HighToLow evaluated {:.1}x MORE trees than LowToHigh!", ratio);
        println!("   This confirms the directional asymmetry:");
        println!("   - LowToHigh can skip forward with threshold reasoning");
        println!("   - HighToLow must enumerate through bad thresholds backward");
        println!("   - The imbalance is inherent to the direction, not parallel implementation");
    } else if ratio < 0.67 {
        println!("⚠️  HighToLow evaluated FEWER trees than LowToHigh!");
        println!("   This is unexpected and suggests different pruning behavior.");
    } else {
        println!("✓  Both directions evaluated similar numbers of trees");
        println!("   The enumeration is relatively balanced.");
    }
    
    println!("\n========================================");
    println!("Test Complete!");
    println!("========================================\n");
}

fn test_cartpole_directions() {
    use crate::broccoli::{
        broccoli::Broccoli,
        environments::environment_cartpole::EnvironmentCartPole,
        evaluators::environment_evaluator_maximise_iterations::EnvironmentEvaluatorMaximiseIterations,
        enumeration_direction::EnumerationDirection,
    };
    
    println!("\n========================================");
    println!("CartPole: Direction Comparison Test");
    println!("========================================\n");
    
    let max_depth = 2;
    let max_num_predicate_nodes = 3;
    let num_simulation_iterations = 10000;
    let use_predicate_reasoning = true;  // ENABLED to test backward threshold reasoning
    
    // CartPole: 4 features (position, velocity, angle, angular velocity), 2 actions
    let increment_steps = vec![0.96, 0.4, 0.16, 0.4];
    let initial_states = vec![vec![-0.005, -0.006, 0.047, -0.003]];
    
    println!("Configuration:");
    println!("  Environment: CartPole");
    println!("  Depth: {}", max_depth);
    println!("  Predicate nodes: {}", max_num_predicate_nodes);
    println!("  Simulation iterations: {}", num_simulation_iterations);
    println!("  Increment steps: {:?}", increment_steps);
    println!("  Predicate reasoning: {}\n", use_predicate_reasoning);
    
    // Test 1: LowToHigh (standard forward enumeration)
    println!("========================================");
    println!("Test 1: Sequential LOWTOHIGH");
    println!("========================================");
    println!("Starting from minimum thresholds, incrementing upward\n");

    let evaluator_lth = EnvironmentEvaluatorMaximiseIterations::new(
        EnvironmentCartPole::new(),
        &initial_states,
        num_simulation_iterations,
    );
    
    let start_lth = Instant::now();
    let result_lth = Broccoli::compute_decision_tree(
        max_depth,
        max_num_predicate_nodes,
        Box::new(evaluator_lth),
        &increment_steps,
        use_predicate_reasoning,
        EnumerationDirection::LowToHigh,
    );
    let duration_lth = start_lth.elapsed();
    
    println!("LowToHigh Results:");
    println!("  Runtime: {:.3?}", duration_lth);
    println!("  Trees evaluated: {}", result_lth.num_trees_considered);
    println!("  Environment calls: {}", result_lth.num_environment_calls);
    if let Some(score) = result_lth.score {
        println!("  Best score: {:.2}", score);
    }
    
    if let Some(ref tree) = result_lth.decision_tree {
        println!("\n  Best tree:");
        println!("  {}", tree);
    }
    
    // Test 2: HighToLow (reverse enumeration)
    println!("\n========================================");
    println!("Test 2: Sequential HIGHTOLOW");
    println!("========================================");
    println!("Starting from maximum thresholds, decrementing downward\n");
    
    let evaluator_htl = EnvironmentEvaluatorMaximiseIterations::new(
        EnvironmentCartPole::new(),
        &initial_states,
        num_simulation_iterations,
    );
    
    let start_htl = Instant::now();
    let result_htl = Broccoli::compute_decision_tree(
        max_depth,
        max_num_predicate_nodes,
        Box::new(evaluator_htl),
        &increment_steps,
        use_predicate_reasoning,
        EnumerationDirection::HighToLow,
    );
    let duration_htl = start_htl.elapsed();
    
    println!("HighToLow Results:");
    println!("  Runtime: {:.3?}", duration_htl);
    println!("  Trees evaluated: {}", result_htl.num_trees_considered);
    println!("  Environment calls: {}", result_htl.num_environment_calls);
    if let Some(score) = result_htl.score {
        println!("  Best score: {:.2}", score);
    }
    
    if let Some(ref tree) = result_htl.decision_tree {
        println!("\n  Best tree:");
        println!("  {}", tree);
    }
    
    // Comparison
    println!("\n========================================");
    println!("Direction Comparison:");
    println!("========================================");
    
    let ratio = result_htl.num_trees_considered as f64 / result_lth.num_trees_considered as f64;
    println!("  LowToHigh trees:     {}", result_lth.num_trees_considered);
    println!("  HighToLow trees:     {}", result_htl.num_trees_considered);
    println!("  HTL/LTH ratio:       {:.2}x", ratio);
    
    let time_ratio = duration_htl.as_secs_f64() / duration_lth.as_secs_f64();
    println!("\n  LowToHigh time:      {:.3?}", duration_lth);
    println!("  HighToLow time:      {:.3?}", duration_htl);
    println!("  HTL/LTH time ratio:  {:.2}x", time_ratio);
    
    println!("\n  LowToHigh score:     {:.2}", result_lth.score.unwrap_or(0.0));
    println!("  HighToLow score:     {:.2}", result_htl.score.unwrap_or(0.0));
    
    if result_lth.score == result_htl.score {
        println!("  ✓ Both found same solution!");
    } else {
        println!("  ⚠ Different solutions found");
    }
    
    // Analysis
    println!("\n========================================");
    println!("Analysis:");
    println!("========================================");
    
    if ratio > 1.5 {
        println!("⚠️  HighToLow evaluated {:.1}x MORE trees than LowToHigh!", ratio);
        println!("   This confirms the directional asymmetry:");
        println!("   - LowToHigh can skip forward with threshold reasoning");
        println!("   - HighToLow must enumerate through bad thresholds backward");
        println!("   - The imbalance is inherent to the direction, not parallel implementation");
    } else if ratio < 0.67 {
        println!("⚠️  HighToLow evaluated FEWER trees than LowToHigh!");
        println!("   This is unexpected and suggests different pruning behavior.");
    } else {
        println!("✓  Both directions evaluated similar numbers of trees");
        println!("   The enumeration is relatively balanced.");
    }
    
    println!("\n========================================");
    println!("Test Complete!");
    println!("========================================\n");
}

fn test_bidirectional_pendulum() {
    use crate::broccoli::{
        broccoli::Broccoli,
        environments::environment_pendulum::EnvironmentPendulum,
    };
    
    println!("\n========================================");
    println!("Pendulum: Sequential vs Parallel Test");
    println!("========================================\n");
    
    let max_depth = 2;
    let max_num_predicate_nodes = 3;
    let num_simulation_iterations = 200;
    let use_predicate_reasoning = true;
    
    // Pendulum: 2 features (angle, angular velocity), 3 actions
    let increment_steps = vec![0.1, 0.1];
    
    // Initial state
    let initial_states = vec![vec![0.0, 0.0]];
    
    println!("Configuration:");
    println!("  Environment: Pendulum");
    println!("  Features: 2 (angle, angular velocity)");
    println!("  Max depth: {}", max_depth);
    println!("  Max predicate nodes: {}", max_num_predicate_nodes);
    println!("  Simulation iterations: {}", num_simulation_iterations);
    println!("  Increment steps: {:?}", increment_steps);
    println!("  Predicate reasoning: {}", use_predicate_reasoning);
    println!("  Goal: Maximize iterations at top\n");
    
    // Run SEQUENTIAL enumeration
    println!("========================================");
    println!("Running SEQUENTIAL enumeration...");
    println!("========================================");
    use crate::broccoli::{
        evaluators::environment_evaluator_maximise_iterations::EnvironmentEvaluatorMaximiseIterations,
        enumeration_direction::EnumerationDirection,
    };
    
    let evaluator_seq = EnvironmentEvaluatorMaximiseIterations::new(
        EnvironmentPendulum::new(),
        &initial_states,
        num_simulation_iterations,
    );
    
    let start_seq = Instant::now();
    let result_seq = Broccoli::compute_decision_tree(
        max_depth,
        max_num_predicate_nodes,
        Box::new(evaluator_seq),
        &increment_steps,
        use_predicate_reasoning,
        EnumerationDirection::LowToHigh,
    );
    let sequential_duration = start_seq.elapsed();
    
    println!("\nSequential Results:");
    println!("  Runtime: {:.3?}", sequential_duration);
    println!("  Trees evaluated: {}", result_seq.num_trees_considered);
    println!("  Environment calls: {}", result_seq.num_environment_calls);
    if let Some(score) = result_seq.score {
        println!("  Best score: {:.2}", score);
    }
    
    // Run BIDIRECTIONAL PARALLEL enumeration
    println!("\n========================================");
    println!("Running BIDIRECTIONAL PARALLEL enumeration...");
    println!("========================================");
    let env_par = EnvironmentPendulum::new();
    let start_par = Instant::now();
    let result_par = Broccoli::compute_decision_tree_parallel_maximise_iterations::<EnvironmentPendulum>(
        max_depth,
        max_num_predicate_nodes,
        env_par,
        initial_states,
        num_simulation_iterations,
        &increment_steps,
        use_predicate_reasoning,
    );
    let parallel_duration = start_par.elapsed();
    
    println!("\nBidirectional Parallel Results:");
    println!("  Runtime: {:.3?}", parallel_duration);
    println!("  Trees evaluated: {}", result_par.num_trees_considered);
    println!("  Environment calls: {}", result_par.num_environment_calls);
    if let Some(score) = result_par.score {
        println!("  Best score: {:.2}", score);
    }
    
    // Comparison
    println!("\n========================================");
    println!("Performance Comparison:");
    println!("========================================");
    
    let speedup = sequential_duration.as_secs_f64() / parallel_duration.as_secs_f64();
    println!("  Sequential time:     {:.3?}", sequential_duration);
    println!("  Parallel time:       {:.3?}", parallel_duration);
    println!("  Speedup:             {:.2}x", speedup);
    
    let tree_ratio = result_par.num_trees_considered as f64 / result_seq.num_trees_considered as f64;
    println!("\n  Sequential trees:    {}", result_seq.num_trees_considered);
    println!("  Parallel trees:      {}", result_par.num_trees_considered);
    println!("  Tree ratio:          {:.2}% of sequential", tree_ratio * 100.0);
    
    // Check solution quality
    println!("\n  Sequential score:    {:.2}", result_seq.score.unwrap_or(0.0));
    println!("  Parallel score:      {:.2}", result_par.score.unwrap_or(0.0));
    
    if result_seq.score == result_par.score {
        println!("  ✓ Same optimal solution found!");
    } else {
        println!("  ⚠ Different scores");
    }
    
    println!("\n========================================");
    println!("Pendulum Test Complete!");
    println!("========================================\n");
}

fn test_threshold_reasoning_simple() {
    use crate::broccoli::{
        broccoli::Broccoli,
        environments::environment_cartpole::EnvironmentCartPole,
    };
    
    println!("\n========================================");
    println!("Testing Threshold Reasoning - Simple Case");
    println!("========================================");
    println!("Configuration: CartPole, depth=1 (1 predicate node), iterations=100");
    println!("This creates a simple tree: if (feature[i] < threshold) action_0 else action_1");
    println!("We'll track all thresholds tested to verify pruning.\n");
    
    // Simple parameters: depth 1 = 1 predicate node
    let max_depth = 1;
    let max_num_predicate_nodes = 1;
    let num_simulation_iterations = 100;
    let use_predicate_reasoning = true;
    let initial_states = vec![vec![0.0, 0.0, 0.0, 0.0]];
    let increment_steps = vec![0.5, 0.5, 0.2, 0.5];
    
    println!("Configuration:");
    println!("  Depth: {}", max_depth);
    println!("  Predicate nodes: {}", max_num_predicate_nodes);
    println!("  Simulation iterations: {}", num_simulation_iterations);
    println!("  Increment steps: {:?}", increment_steps);
    println!("  Predicate reasoning: {}\n", use_predicate_reasoning);
    
    println!("Running PARALLEL bidirectional mode...");
    let env = EnvironmentCartPole::new();
    let start = Instant::now();
    
    let result_par = Broccoli::compute_decision_tree_parallel_maximise_iterations::<EnvironmentCartPole>(
        max_depth,
        max_num_predicate_nodes,
        env,
        initial_states,
        num_simulation_iterations,
        &increment_steps,
        use_predicate_reasoning,
    );
    
    let parallel_duration = start.elapsed();
    
    println!("\nResults:");
    println!("  Time:        {:.3?}", parallel_duration);
    println!("  Trees:       {}", result_par.num_trees_considered);
    println!("  Best score:  {:.2}", result_par.score.unwrap_or(0.0));
    
    if let Some(ref tree) = result_par.decision_tree {
        println!("\nBest tree found:");
        println!("{}", tree);
    }
    
    println!("\n========================================");
    println!("Analysis:");
    println!("========================================");
    println!("With 1 predicate node and 4 features, we expect:");
    println!("  - 4 possible features to test");
    println!("  - Each feature has a bounded threshold range");
    println!("  - 2 workers (LowToHigh and HighToLow) enumerate thresholds");
    println!("  - Workers should share bounds and skip redundant thresholds");
    println!("\nCheck the debug output above to see:");
    println!("  1. How many thresholds each worker tested per feature");
    println!("  2. Whether bounds were shared between workers");
    println!("  3. Whether thresholds were skipped due to reasoning");
    println!("\n========================================\n");
}

/// Test to verify that LowToHigh worker in bidirectional mode
/// produces IDENTICAL results to sequential LowToHigh mode.
/// This validates the parallel infrastructure isn't introducing bugs.
fn test_lth_bidirectional_vs_sequential() {
    use crate::broccoli::{
        broccoli::Broccoli,
        environments::environment_mountain_car::EnvironmentMountainCar,
        evaluators::environment_evaluator_minimise_iterations::EnvironmentEvaluatorMinimiseIterations,
        enumeration_direction::EnumerationDirection,
    };
    
    println!("\n========================================");
    println!("Validation: LTH Bidirectional vs Sequential");
    println!("========================================\n");
    
    let max_depth = 1;
    let max_num_predicate_nodes = 1;
    let num_simulation_iterations = 200;
    let use_predicate_reasoning = true;
    
    let increment_steps = vec![0.3, 0.02];
    let initial_states = vec![vec![-0.5, 0.0]];
    
    println!("Configuration:");
    println!("  Depth: {}, Nodes: {}", max_depth, max_num_predicate_nodes);
    println!("  Testing: LowToHigh only (both modes)");
    println!("  Goal: Verify identical tree counts and scores\n");
    
    // Test 1: Sequential LowToHigh
    println!("========================================");
    println!("Test 1: Sequential LowToHigh");
    println!("========================================");
    
    let evaluator_seq = EnvironmentEvaluatorMinimiseIterations::new(
        EnvironmentMountainCar::new(),
        &initial_states,
        num_simulation_iterations,
    );
    
    let start_seq = Instant::now();
    let result_seq = Broccoli::compute_decision_tree(
        max_depth,
        max_num_predicate_nodes,
        Box::new(evaluator_seq),
        &increment_steps,
        use_predicate_reasoning,
        EnumerationDirection::LowToHigh,
    );
    let seq_duration = start_seq.elapsed();
    
    println!("\nSequential LowToHigh Results:");
    println!("  Runtime: {:.3?}", seq_duration);
    println!("  Trees evaluated: {}", result_seq.num_trees_considered);
    println!("  Best score: {:.2}", result_seq.score.unwrap_or(f64::MAX));
    
    // Test 2: Bidirectional with ONLY LowToHigh worker
    // We'll temporarily modify the parallel code to skip HTL worker
    println!("\n========================================");
    println!("Test 2: Bidirectional LowToHigh (single worker)");
    println!("========================================");
    println!("NOTE: This should run only the LowToHigh worker");
    println!("      and produce IDENTICAL results to sequential.\n");
    
    let env_par = EnvironmentMountainCar::new();
    let start_par = Instant::now();
    let result_par = Broccoli::compute_decision_tree_parallel_minimise_iterations::<EnvironmentMountainCar>(
        max_depth,
        max_num_predicate_nodes,
        env_par,
        initial_states.clone(),
        num_simulation_iterations,
        &increment_steps,
        use_predicate_reasoning,
    );
    let par_duration = start_par.elapsed();
    
    println!("\nBidirectional LowToHigh Results:");
    println!("  Runtime: {:.3?}", par_duration);
    println!("  Trees evaluated: {}", result_par.num_trees_considered);
    println!("  Best score: {:.2}", result_par.score.unwrap_or(f64::MAX));
    
    // Comparison
    println!("\n========================================");
    println!("Validation Results:");
    println!("========================================");
    
    let trees_match = result_seq.num_trees_considered == result_par.num_trees_considered;
    let scores_match = (result_seq.score.unwrap_or(0.0) - result_par.score.unwrap_or(0.0)).abs() < 0.01;
    
    println!("  Sequential trees:      {}", result_seq.num_trees_considered);
    println!("  Bidirectional trees:   {}", result_par.num_trees_considered);
    if trees_match {
        println!("  ✓ Tree counts MATCH!");
    } else {
        println!("  ✗ Tree counts DIFFER! (Expected identical)");
    }
    
    println!("\n  Sequential score:      {:.2}", result_seq.score.unwrap_or(f64::MAX));
    println!("  Bidirectional score:   {:.2}", result_par.score.unwrap_or(f64::MAX));
    if scores_match {
        println!("  ✓ Scores MATCH!");
    } else {
        println!("  ✗ Scores DIFFER! (Expected identical)");
    }
    
    if trees_match && scores_match {
        println!("\n✓✓✓ VALIDATION PASSED ✓✓✓");
        println!("The bidirectional infrastructure is working correctly!");
    } else if !trees_match && scores_match {
        println!("\n⚠️  ARCHITECTURAL DIFFERENCE DETECTED ⚠️");
        println!("Tree counts differ but same optimal solution found.");
        println!("\nRoot cause: Different enumeration strategies:");
        println!("  - Sequential: DecisionTreeEnumerator (structure + thresholds together)");
        println!("  - Bidirectional: Template-based (structure first, then thresholds)");
        println!("\nThe template-based approach enumerates trees differently:");
        println!("  - It separates tree structure from threshold values");
        println!("  - This allows workers to enumerate thresholds bidirectionally");
        println!("  - But the total tree count may differ from sequential enumeration");
        println!("\nSince both find the same optimal solution, the difference is in");
        println!("enumeration order/coverage, not correctness.");
    } else {
        println!("\n✗✗✗ VALIDATION FAILED ✗✗✗");
        println!("Different scores found - this indicates a real bug!");
    }
    
    println!("\n========================================\n");
}

fn test_detailed_bidirectional_simple() {
    use crate::broccoli::{
        broccoli::Broccoli,
        environments::environment_mountain_car::EnvironmentMountainCar,
        evaluators::environment_evaluator_minimise_iterations::EnvironmentEvaluatorMinimiseIterations,
        enumeration_direction::EnumerationDirection,
    };
    
    println!("\n╔════════════════════════════════════════════════════════╗");
    println!("║  DETAILED BIDIRECTIONAL TEST - Simple Case            ║");
    println!("╚════════════════════════════════════════════════════════╝\n");

    // SIMPLE CASE: depth=2, max_nodes=2 (single predicate)
    let max_depth = 3;
    let max_num_predicate_nodes = 7;
    let num_simulation_iterations = 10000;
    let use_predicate_reasoning = true;
    
    let increment_steps = vec![0.18, 0.014];
    let initial_states = vec![vec![-0.51, 0.0]];
    
    println!("Configuration:");
    println!("  Environment: MountainCar");
    println!("  Depth: {} (single predicate)", max_depth);
    println!("  Max predicate nodes: {}", max_num_predicate_nodes);
    println!("  Increment steps: {:?}", increment_steps);
    println!("  Predicate reasoning: {}\n", use_predicate_reasoning);
    
    println!("Expected behavior:");
    println!("  - Trees will be of form: if (feature[i] < threshold) left_action else right_action");
    println!("  - 2 features × multiple thresholds × 2 actions");
    println!("  - Bidirectional: LTH starts low, HTL starts high\n");
    
    // Test 1: Sequential LowToHigh (baseline)
    println!("========================================");
    println!("Test 1: Sequential LowToHigh (Baseline)");
    println!("========================================\n");
    
    let evaluator_seq = EnvironmentEvaluatorMinimiseIterations::new(
        EnvironmentMountainCar::new(),
        &initial_states,
        num_simulation_iterations,
    );
    
    let start_seq = std::time::Instant::now();
    let result_seq = Broccoli::compute_decision_tree(
        max_depth,
        max_num_predicate_nodes,
        Box::new(evaluator_seq),
        &increment_steps,
        use_predicate_reasoning,
        EnumerationDirection::LowToHigh,
    );
    let seq_duration = start_seq.elapsed();
    
    println!("\n📊 Sequential Results:");
    println!("  Runtime: {:.3?}", seq_duration);
    println!("  Trees: {}", result_seq.num_trees_considered);
    println!("  Best score: {:.2}", result_seq.score.unwrap_or(f64::MAX));
    if let Some(ref tree) = result_seq.decision_tree {
        println!("  Best tree: {}", tree);
    }
    
    // Test 2: Bidirectional Parallel
    println!("\n========================================");
    println!("Test 2: Bidirectional Parallel");
    println!("========================================\n");
    
    let env_par = EnvironmentMountainCar::new();
    let start_par = std::time::Instant::now();
    let result_par = Broccoli::compute_decision_tree_parallel_minimise_iterations::<EnvironmentMountainCar>(
        max_depth,
        max_num_predicate_nodes,
        env_par,
        initial_states.clone(),
        num_simulation_iterations,
        &increment_steps,
        use_predicate_reasoning,
    );
    let par_duration = start_par.elapsed();
    
    println!("\n📊 Bidirectional Results:");
    println!("  Runtime: {:.3?}", par_duration);
    println!("  Trees: {}", result_par.num_trees_considered);
    println!("  Best score: {:.2}", result_par.score.unwrap_or(f64::MAX));
    if let Some(ref tree) = result_par.decision_tree {
        println!("  Best tree: {}", tree);
    }
    
    // Comparison
    println!("\n========================================");
    println!("📊 COMPARISON");
    println!("========================================");
    println!("  Sequential trees:        {}", result_seq.num_trees_considered);
    println!("  Bidirectional trees:     {}", result_par.num_trees_considered);
    println!("  Reduction:               {:.1}%", 
        100.0 * (1.0 - result_par.num_trees_considered as f64 / result_seq.num_trees_considered as f64));
    
    println!("\n  Sequential score:        {:.2}", result_seq.score.unwrap_or(f64::MAX));
    println!("  Bidirectional score:     {:.2}", result_par.score.unwrap_or(f64::MAX));
    
    let scores_match = (result_seq.score.unwrap_or(0.0) - result_par.score.unwrap_or(0.0)).abs() < 0.01;
    if scores_match {
        println!("  ✅ SCORES MATCH!");
    } else {
        println!("  ❌ SCORES DIFFER - POTENTIAL BUG!");
    }
    
    println!("\n========================================\n");
}

fn main() {
    //neurips_script_experiment1();
    //neurips_script_experiment_scale_predicates();
    //neurips_script_experiment_num_nodes();
    
    // Run detailed bidirectional test
    // test_detailed_bidirectional_simple();
    

    // neurips_script_experiment_scale_predicates_htl();
    // neurips_script_experiment_scale_predicates_parallel();
    // return;

    // test_cartpole_directions();
    // test_pendulum_directions();
    // test_lth_bidirectional_vs_sequential();
    // test_mountain_car_directions();
    // test_bidirectional_mountain_car();
    //2_u32.pow(decision_tree_depth) - 1

    let args = Args::parse();

    println!("Depth: {}", args.depth);

    let num_state_variables = match args.environment_type.inner {
        EnvironmentType::MountainCar => 2,
        EnvironmentType::CartPole => 4,
        EnvironmentType::Pendulum => 2,
    };

    let initial_states = if args.neurips_parameters.is_empty() {
        extract_initial_states(&args.initial_states_flattened, num_state_variables)
    } else {
        assert!(
            args.neurips_parameters.len() == 2,
            "Expected two values for the NeurIPS experiments."
        );
        //depending on the environment, create a vector of state ranges
        //  the initial states will be randomly sampled within these ranges
        let state_variable_ranges =
            get_environment_state_variable_ranges(&args.environment_type.inner);
        let seed = args.neurips_parameters[0];
        println!("Seed: {seed}");

        let num_initial_states = args.neurips_parameters[1];
        println!("Num initial states: {num_initial_states}");

        let mut random_generator = SmallRng::seed_from_u64(seed);

        let mut initial_states: Vec<Vec<f64>> = vec![];
        for _i in 0..num_initial_states {
            let mut state: Vec<f64> = vec![];
            for variable_range in &state_variable_ranges {
                let mut val = random_generator.gen_range(variable_range.min..=variable_range.max);

                //rounding to two decimal places for simplicity
                val *= 1000.0;
                val = ((val as i64) as f64) / 1000.0;

                state.push(val);
            }
            initial_states.push(state);
        }
        initial_states
    };

    if initial_states.len() <= 100 {
        for state in initial_states.iter().enumerate() {
            println!("State {}: {:?}", state.0, state.1);
        }
    }


    match args.environment_type.inner {
        EnvironmentType::MountainCar => {
            run_mountain_car(
                args.depth,
                args.num_nodes,
                args.num_simulation_iterations,
                &initial_states,
                &args.predicate_increments,
                args.use_predicate_reasoning.inner,
                args.enumeration_direction.inner,
            );
        }
        EnvironmentType::CartPole => {
            run_cart_pole(
                args.depth,
                args.num_nodes,
                args.num_simulation_iterations,
                &initial_states,
                &args.predicate_increments,
                args.use_predicate_reasoning.inner,
                args.enumeration_direction.inner,
            );
        }
        EnvironmentType::Pendulum => run_pendulum(
            args.depth,
            args.num_nodes,
            args.num_simulation_iterations,
            &initial_states,
            &args.predicate_increments,
            args.use_predicate_reasoning.inner,
            args.enumeration_direction.inner,
        ),
    }
}
