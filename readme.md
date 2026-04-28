# LAUNCHING EXAMPLES

## Training the model(s)
python main.py -r train -voc_size 94 -a LSTM -n_layers 2 -hidden_size 128 -lr 0.001  -patience 3 -max_epochs 25 -batch_size 32

## Trying the model(s) (and show the Loss during Training)
python main.py -r try_all -temp 1.0
python main.py -r try_one -voc_size 94 -a LSTM -n_layers 2 -hidden_size 128 -lr 0.001  -patience 3 -max_epochs 25 -batch_size 32  -temp 1.0

## testuating the model(s) without saving the generated passwords
python main.py -r test_all -n_pwd 1000 -temp 1.0
python main.py -r test_one -voc_size 94 -a LSTM -n_layers 2 -hidden_size 128 -lr 0.001  -patience 3 -max_epochs 25 -batch_size 32 -temp 1.0 -n_pwd 1000

## Showing the Evaluation comparison between the several model(s)
python main.py -r show

## Evaluating the model(s) and saving the generated passwords
python main.py -r test_all -n_pwd 1000 -temp 1.0 -save_test
python main.py -r test_one -voc_size 94 -a LSTM -n_layers 2 -hidden_size 128 -lr 0.001  -patience 3 -max_epochs 25 -batch_size 32 -n_pwd 1000 -temp 1.0 -save_test





# Information

There is a "requirements.txt" file used for Google Colab (to import the several needed libraries)

The "models" folder contains the trained models (extension ".pt")
The "losses" folder contains the losses from the trained models, with the "training_time", "best_epoch", "best_loss", "epochs", "losses" saved (extension ".json")
The "results" folder contains the testuation results from the trained models, with the "model_name", "n_generated" (number of passwords generated), "n_matches" (between the "test_mdp.txt" and the model), "test_size" ("test_mdp.txt" size), "accuracy" (number of passwords found in the generated password set), "recall" (number of passwords found in the "test_mdp.txt" password set) (extension ".json")

There is the special folder "process_to_find_the_best_model" containing all the steps leading to the best final model found !