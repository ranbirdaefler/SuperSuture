"""Run the AIxSuture authors' train.py (Hoffmann et al. 2024) as published, keeping the test-set probabilities.

    python run_tsn.py <code_dir> <probs.csv> -- <train.py arguments>

Two changes to what train.py does, neither of which changes the trained model or the checkpoint chosen:
  1. train.py runs a full validation pass after every epoch but reads it only on evaluation epochs
     ((epoch + 1) % eval_freq == 0 or the last epoch; checkpoints are saved on a subset of those). The passes
     whose result is discarded are skipped.
  2. On the test pass (after training, best-validation-F1 checkpoint), each video's softmax over the
     segment-averaged output is written to <probs.csv>, beside the argmax that train.py itself logs.
Everything else (model, frozen layers, sampling, optimiser, epochs, checkpoint choice, test procedure) is train.py's.
"""
import csv, os, sys, time
import torch
code, probs_out = sys.argv[1], os.path.abspath(sys.argv[2])
argv = sys.argv[sys.argv.index('--') + 1:]
sys.path.insert(0, code)
# models.py imports bninception (absent from the repository; used only by an architecture not run here)
sys.path.insert(1, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'stubs'))
import train as T

calls, rows, t0 = [0], [], [time.time()]


def validate(data_loader, model, metrics_collection):
    i = calls[0]; calls[0] += 1
    a = T.args
    if i < a.epochs:
        print(f'[run_tsn] epoch {i} done, {time.time() - t0[0]:.0f} s since start', flush=True)
        if not ((i + 1) % a.eval_freq == 0 or i == a.epochs - 1):
            return None, None          # train.py reads metrics/results only on evaluation epochs
    test = i >= a.epochs
    # from here on identical to train.validate, plus the probabilities are kept on the test pass
    metrics_collection.reset()
    model.eval()
    with torch.inference_mode():
        results = []
        for _, batch in enumerate(data_loader):
            trial_id, data, target = batch
            out, target = T.forward_pass(data, target, model)
            pred = torch.mean(out, 0).squeeze()
            _output = torch.nn.Softmax(dim=-1)(pred)
            prediction = torch.tensor([torch.argmax(_output)]).to(T.device_gpu)
            results.append([trial_id, target.item(), prediction.item()])
            if test:
                vid = trial_id[0] if isinstance(trial_id, (list, tuple)) else str(trial_id)
                rows.append([vid, target.item(), prediction.item(), *[float(p) for p in _output.tolist()]])
            metrics_collection(prediction, target)
        metrics = metrics_collection.compute()
    return metrics, results


T.validate = validate
T.args = T.parser.parse_args(argv)
T.args.num_class = 3
T.args.video_suffix = ""
T.main()
with open(probs_out, 'w', newline='') as fh:
    w = csv.writer(fh); w.writerow(['video', 'target', 'class_pred', 'p_novice', 'p_intermediate', 'p_proficient'])
    w.writerows(rows)
print(f'[run_tsn] wrote {len(rows)} test videos to {probs_out}', flush=True)
