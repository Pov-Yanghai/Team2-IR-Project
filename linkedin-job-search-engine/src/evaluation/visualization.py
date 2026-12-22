def plot_metrics(metrics, output_path):
	import matplotlib.pyplot as plt
	names = list(metrics); values = [metrics[name] for name in names]
	figure, axis = plt.subplots(); axis.bar(names, values); axis.set_ylim(0, 1); figure.tight_layout(); figure.savefig(output_path); plt.close(figure)
