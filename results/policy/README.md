# Order thresholds on new inventory notices

The follow-up uses the original simulator with new histories, eight new pairs of plan names and eight new ruling templates. It measures realized costs on 2,048 pairs. The old Inventory, rewrite and Dispatch panels are sensitivity checks. Each entry in predictions.npz contains consecutive paired notices, with order quantities or regrets in the same order as the generator. A pair shares the baseline history, future demand draw and event draw. None of the readers is fine-tuned.

Run the following commands from this directory with Python 3.12, NumPy and SciPy. Use one BLAS thread for the numerical fit. No model download or project archive is required for these six checks.

    python orders.py
    python score.py
    python eligibility.py
    python tables.py
    python inputs.py
    python predict.py smoke

The fit command needs SciPy. It replays the full training and validation path and checks the frozen parameters. The other checks use only NumPy and the Python standard library. The score command regenerates the fresh inputs and outcomes, verifies the input, fit and prediction hashes, reconstructs the costs of all ten orders and checks the saved decisions, metrics, paired intervals and tests. The last two commands check the archived synthetic histories, regenerate texts.json locally and check the 8,192 prompts. The original input arrays are verified by SHA-256. We allow 1e-12 absolute and relative tolerance only when comparing regenerated histories and demands across numerical libraries. The tables command verifies the order policies and their paired contrasts. Add --write to regenerate those rows in the tables directory.

## Design and interpretation

- protocol.md and lock.json record the development choices and training inputs. fit.json contains all regularization trials. The 480 training pairs and 96 validation pairs have separate files. A five-coefficient linear score predicts whether an adjacent increase saves money on realized training demand. Unit and Cost use identical features and separate validation choices. Both use the full event probabilities. The equal control fits Cost with no access to the ruling.
- Half and Full directly minimize expected cost with a frozen reader at half and full event probability. The original plan-label classifier (ce) and its switch penalty (boundary) use the Half solver. Point keeps full probability and uses the mean path of each scenario. Unit and Cost use the frozen reader scores, independent of the old fitted classifier.
- manifest.json commits to the model metadata, generator, observed demands, inference inputs and training lock. sealed.npz contains local evaluation data. The prediction script reads no realized demands. The scalar outcomes are the mean regret of each policy and the differences Cost minus each control. Lower is better. The prespecified family covers both readers and three comparisons. Bootstrap intervals are pointwise. The checks in eligibility.py on endpoint sensitivity and equal mixtures of the fixed policies are descriptive follow-ups. No follow-up changes the learned parameters or the six tests.
- The learned policy improves over Half on new pairs. Full yields the lowest regret for both readers on that panel. For the larger reader, both Full and Unit improve over Cost after multiplicity correction. The simulator draws events using the stated probabilities. Real documents may supply different or less reliable information.

## Optional inference with local checkpoints

The archived logits, projections, paths and per-run JSON receipts suffice for the CPU checks. For independent GPU inference, use a separate empty directory containing generator.py, predict.py, models.json, manifest.json, lock.json, old_heads.npz and histories.npy and the texts.json written by inputs.py. Use the matching cached checkpoints under the directory names recorded in models.json. The predictor checks their file hashes and uses exclusive output creation. Use the GPU environments recorded in the receipts with a compatible Chronos installation for the numerical model.

    python predict.py smoke
    python predict.py bolt --cache /path/to/cache
    python predict.py 2B --cache /path/to/cache
    python predict.py 9B --cache /path/to/cache

To score these new outputs, use a fresh copy of the policy directory with the three corresponding NPZ and JSON pairs replaced by the new files. Omit predictions.npz and results.json from this copy. Keep the sibling statistics.npz in place and run python score.py --write. The script verifies the frozen inputs and each run's receipt. GPU precision and libraries can affect individual logits. Keep the released predictions for comparison.

## Replaying the generator

Use inputs.py to regenerate the inference prompts and score.py to verify the simulated outcomes. The original generator and locked training and inference scripts are kept byte-for-byte for their SHA-256 checks. The archive export block in panel.py used private project scripts during construction. The public commands call its generate function directly and need only the included arrays. Run the documented checks with assertions enabled. All arrays contain synthetic data or model outputs.
