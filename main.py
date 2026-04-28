import functions as fun

# rning Logic (args value found through Terminal)
if fun.par.args.run == "train":
    fun.train_model(train_file="data/train_mdp.txt", eval_file="data/eval_mdp.txt", visualize_loss=True)
elif fun.par.args.run == "try_one":
    fun.try_model(model_file=fun.par.model_file, visualize_loss=True)
elif fun.par.args.run == "try_all":
    fun.try_all_models(visualize_loss=True)    
elif fun.par.args.run == "test_one":
    fun.test_model(test_file="data/test_mdp.txt", show_found_passwords=False, save_folder="results/")
elif fun.par.args.run == "test_all":
    fun.test_all_models(test_file="data/test_mdp.txt", show_found_passwords=False, save_folder="results/")
elif fun.par.args.run == "show":
    fun.compare_model_results(save_folder="results/")
else:
    print("Select a correct \"-r\" -> find the \"help\" section in the file \"parser.py\"")