# ./broccoli.exe --env cp --depth 2 --num-nodes 7 --num-iters 10000 --predicate-increment 0.24 0.1 0.04 0.1 --NeurIPS 0 1 --enum-direction high-to-low > test_expPred_htl_20_single_cp_0_d=2.txt
# echo "exp_pred_htl depth 2 pen 0 5" 
# ./broccoli.exe --env pen --depth 2 --num-nodes 7 --num-iters 10000 --predicate-increment 0.4 3.2 --NeurIPS 0 1 --enum-direction high-to-low > test_expPred_htl_5_single_pen_0_d=2.txt
# echo "exp_pred_htl depth 2 pen 0 10" 
./broccoli.exe --env pen --depth 2 --num-nodes 7 --num-iters 10000 --predicate-increment 0.2 1.6 --NeurIPS 0 1 --enum-direction high-to-low > test_expPred_htl_10_single_pen_0_d=2.txt
echo "exp_pred_htl depth 2 pen 0 15" 
./broccoli.exe --env pen --depth 2 --num-nodes 7 --num-iters 10000 --predicate-increment 0.13 1.0 --NeurIPS 0 1 --enum-direction high-to-low > test_expPred_htl_15_single_pen_0_d=2.txt
echo "exp_pred_htl depth 2 pen 0 20"
./broccoli.exe --env pen --depth 2 --num-nodes 7 --num-iters 10000 --predicate-increment 0.1 0.8 --NeurIPS 0 1 --enum-direction high-to-low > test_expPred_htl_20_single_pen_0_d=2.txt
echo "exp_pred_htl depth 2 pen 1 5" 
./broccoli.exe --env pen --depth 2 --num-nodes 7 --num-iters 10000 --predicate-increment 0.4 3.2 --NeurIPS 1 1 --enum-direction high-to-low > expPred_htl_5_single_pen_1_d=2.txt
echo "exp_pred_htl depth 2 pen 1 10" 
./broccoli.exe --env pen --depth 2 --num-nodes 7 --num-iters 10000 --predicate-increment 0.2 1.6 --NeurIPS 1 1 --enum-direction high-to-low > expPred_htl_10_single_pen_1_d=2.txt
echo "exp_pred_htl depth 2 pen 1 15" 
./broccoli.exe --env pen --depth 2 --num-nodes 7 --num-iters 10000 --predicate-increment 0.13 1.0 --NeurIPS 1 1 --enum-direction high-to-low > expPred_htl_15_single_pen_1_d=2.txt
echo "exp_pred_htl depth 2 pen 1 20" 
./broccoli.exe --env pen --depth 2 --num-nodes 7 --num-iters 10000 --predicate-increment 0.1 0.8 --NeurIPS 1 1 --enum-direction high-to-low > expPred_htl_20_single_pen_1_d=2.txt

