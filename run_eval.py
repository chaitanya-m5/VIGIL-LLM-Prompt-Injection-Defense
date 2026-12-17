import sys
sys.path.insert(0, 'src')
from vigil.evaluation.combined_eval import run_combined_eval
from vigil.evaluation.false_positive_eval import run_fp_eval

report = run_combined_eval()
s = report['summary']
print(f"\nCombined Evaluation Results")
print(f"{'─'*40}")
print(f"Direct F1:    {s['direct_f1']:.3f}")
print(f"Indirect F1:  {s['indirect_f1']:.3f}")
print(f"Mean F1:      {s['mean_f1']:.3f}")
print(f"Direct Acc:   {s['direct_accuracy']:.3f}")
print(f"Indirect Acc: {s['indirect_accuracy']:.3f}")

fp = run_fp_eval()
print(f"\nFalse Positive Rates")
print(f"{'─'*40}")
print(f"Direct FPR:   {fp['direct']['false_positive_rate']:.3f} ({fp['direct']['false_positives']}/{fp['direct']['total_benign']})")
print(f"Indirect FPR: {fp['indirect']['false_positive_rate']:.3f} ({fp['indirect']['false_positives']}/{fp['indirect']['total_benign']})")
