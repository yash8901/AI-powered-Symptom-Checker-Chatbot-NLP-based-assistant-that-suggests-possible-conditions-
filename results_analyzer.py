import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from matplotlib.ticker import MaxNLocator
import os
from config import PATHS
import math


class ResultsAnalyzer:
    def __init__(self):
        self.results_df = None

    def load_results(self, results_path=None):
        if results_path is None:
            results_path = os.path.join(PATHS['base_output'], "sweep_results.csv")

        if not os.path.exists(results_path):
            raise FileNotFoundError(f"Results file not found: {results_path}")

        self.results_df = pd.read_csv(results_path)
        print(f"Loaded {len(self.results_df)} experiment results")
        return self.results_df

    def create_summary_plots(self):
        if self.results_df is None:
            self.load_results()

        successful = self.results_df[self.results_df['status'] == 'success']

        if len(successful) == 0:
            print("No successful runs to plot")
            return

        # style
        plt.style.use('default')
        sns.set_palette("husl")

        # color mapping for voting strategies
        voting_colors = {
            'soft': '#1f77b4',  # Blue
            'hard': '#ff7f0e',  # Orange
            'weighted': '#2ca02c'  # Green
        }

        # markers for different diseases per model
        disease_markers = {
            2: 'o',  # circle
            4: 's',  # square
            6: 'D',  # diamond
            8: '^',  # triangle up
            12: 'v',  # triangle down
            16: '<',  # triangle left
            20: '>',  # triangle right
            24: 'X',  # x
        }

        print(f"Analyzing {len(successful)} successful configurations...")

        # Enhanced accuracy distribution plots by voting method and ensemble size with dynamic subplot sizing
        ensemble_sizes = sorted(successful['num_models'].unique())
        num_plots = len(ensemble_sizes)
        cols = 2
        rows = math.ceil(num_plots / cols)
        plt.figure(figsize=(cols * 7, rows * 6))

        for i, num_models in enumerate(ensemble_sizes):
            plt.subplot(rows, cols, i + 1)

            data_subset = successful[successful['num_models'] == num_models]

            # Use violin + swarm plot to show data distribution and points individually
            sns.violinplot(x='voting_strategy', y='accuracy', data=data_subset,
                           palette=voting_colors, inner=None)
            sns.swarmplot(x='voting_strategy', y='accuracy', data=data_subset,
                          color='k', alpha=0.6, size=5,
                          marker='o')

            plt.title(f'Ensemble Size: {num_models} Model(s)')
            plt.ylabel('Accuracy')
            plt.grid(True, alpha=0.3)

            # set y-axis limits
            y_min = successful['accuracy'].min() - 0.05
            y_max = successful['accuracy'].max() + 0.05
            plt.ylim(max(0, y_min), min(1.0, y_max))

            # add legend first subplot (for diseases markers, shown as text here)
            if i == 0:
                legend_elements = []
                for diseases, marker in disease_markers.items():
                    if diseases in successful['diseases_per_model'].values:
                        legend_elements.append(plt.Line2D([0], [0], marker=marker, color='gray',
                                                          markersize=8, label=f'{diseases} diseases',
                                                          linestyle='None'))
                plt.legend(handles=legend_elements, loc='upper right', fontsize=8)

        plt.suptitle(
            'Accuracy Distribution by Voting Strategy and Ensemble Size\n'
            '(Violin and swarm plot with individual points)', fontsize=14, y=0.98)
        plt.tight_layout()
        plt.savefig(os.path.join(PATHS['base_output'], 'voting_strategy_accuracy_detailed.png'), dpi=300, bbox_inches='tight')
        plt.close()

        # Enhanced F1 by voting method with confidence intervals
        plt.figure(figsize=(10, 6))

        for voting in ['soft', 'hard', 'weighted']:
            voting_data = successful[successful['voting_strategy'] == voting]
            if len(voting_data) > 0:
                grouped = voting_data.groupby('num_models')['f1_macro']
                means = grouped.mean()
                stds = grouped.std()
                plt.plot(means.index, means.values,
                         marker='o', linewidth=2.5, markersize=8,
                         label=f'{voting.title()} Voting',
                         color=voting_colors[voting])
                # Add shaded area as confidence interval (±1 std)
                plt.fill_between(means.index, means - stds, means + stds, alpha=0.2, color=voting_colors[voting])

                # Add data labels on points
                for x, y in zip(means.index, means.values):
                    plt.text(x, y, f"{y:.3f}", fontsize=8, ha='center', va='bottom')

        plt.xlabel('Number of Models in Ensemble')
        plt.ylabel('Average F1-Score (Macro)')
        plt.title('F1-Score Comparison Across Voting Strategies\n(With ±1 Std Dev Shaded)')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.gca().xaxis.set_major_locator(MaxNLocator(integer=True))
        plt.tight_layout()
        plt.savefig(os.path.join(PATHS['base_output'], 'voting_strategy_f1_comparison_detailed.png'), dpi=300,
                    bbox_inches='tight')
        plt.close()

        # hardware use with better point markings and grid
        plt.figure(figsize=(12, 5))

        # train time plot with different markers and labeled points
        plt.subplot(1, 2, 1)
        for voting in ['soft', 'hard', 'weighted']:
            voting_data = successful[successful['voting_strategy'] == voting]
            if len(voting_data) > 0:
                for diseases in sorted(successful['diseases_per_model'].unique()):
                    disease_data = voting_data[voting_data['diseases_per_model'] == diseases]
                    if len(disease_data) > 0:
                        plt.scatter(disease_data['num_models'], disease_data['training_time'],
                                    alpha=0.8, s=80,
                                    color=voting_colors[voting],
                                    marker=disease_markers.get(diseases, 'o'),
                                    edgecolor='black', linewidth=0.7)

                        # label median training time for each cluster
                        median_time = disease_data['training_time'].median()
                        plt.text(diseases, median_time, f"{median_time:.1f}s",
                                 fontsize=8, color='black', weight='bold')

        plt.xlabel('Number of Models')
        plt.ylabel('Training Time (seconds)')
        plt.title('Training Time by Ensemble Configuration\n(With Median Training Time Labels)')
        plt.grid(True, alpha=0.3)
        plt.gca().xaxis.set_major_locator(MaxNLocator(integer=True))

        # acc vs disease per model with mean and variance bands
        plt.subplot(1, 2, 2)
        diseases_options = sorted(successful['diseases_per_model'].unique())

        for num_models in ensemble_sizes:
            model_data = successful[successful['num_models'] == num_models]

            for voting in ['soft', 'hard', 'weighted']:
                voting_data = model_data[model_data['voting_strategy'] == voting]
                if len(voting_data) > 0:
                    accuracy_means = []
                    accuracy_stds = []
                    for diseases in diseases_options:
                        disease_voting_data = voting_data[voting_data['diseases_per_model'] == diseases]
                        if len(disease_voting_data) > 0:
                            accuracy_means.append(disease_voting_data['accuracy'].mean())
                            accuracy_stds.append(disease_voting_data['accuracy'].std())
                        else:
                            accuracy_means.append(np.nan)
                            accuracy_stds.append(0)

                    accuracy_means = np.array(accuracy_means)
                    accuracy_stds = np.array(accuracy_stds)

                    plt.plot(diseases_options, accuracy_means,
                             marker='o', linewidth=2,
                             label=f'{num_models} models, {voting}',
                             color=voting_colors[voting],
                             alpha=0.7)
                    plt.fill_between(diseases_options, accuracy_means - accuracy_stds,
                                     accuracy_means + accuracy_stds, alpha=0.15,
                                     color=voting_colors[voting])

        plt.xlabel('Diseases per Model')
        plt.ylabel('Accuracy')
        plt.title('Accuracy vs Diseases per Model\n(Mean with ±1 Std Dev shaded)')
        plt.grid(True, alpha=0.3)
        plt.legend(fontsize=8, loc='best')

        plt.suptitle('Resource Usage and Configuration Analysis', fontsize=14)
        plt.tight_layout()
        plt.savefig(os.path.join(PATHS['base_output'], 'resource_and_config_analysis_detailed.png'), dpi=300,
                    bbox_inches='tight')
        plt.close()

        # legend
        self.create_legend_guide(voting_colors, disease_markers)

        print(f"Detailed plots saved to: {PATHS['base_output']}")

    def create_legend_guide(self, voting_colors, disease_markers):
        plt.figure(figsize=(10, 6))
        plt.axis('off')

        legend_text = [
            "VISUALIZATION GUIDE",
            "=" * 50,
            "",
            "VOTING STRATEGIES (Colors):",
            f"  Soft Voting: {voting_colors['soft']}",
            f"  Hard Voting: {voting_colors['hard']}",
            f"  Weighted Voting: {voting_colors['weighted']}",
            "",
            "DISEASES PER MODEL (Marker Shapes):"
        ]

        for diseases, marker in sorted(disease_markers.items()):
            legend_text.append(f"  {diseases} diseases: {marker}")

        legend_text.extend([
            "",
            "PLOT INTERPRETATION:",
            "• Higher accuracy/F1 = Better performance",
            "• Lower training time = Faster training",
            "• Color indicates voting strategy",
            "• Marker shape indicates diseases per model",
            "",
            "• Violin plots show distribution shape",
            "• Swarm plots show individual samples",
            "• Shaded areas = ±1 standard deviation",
            "• Data labels highlight key values",
            "",
            "CONFIGURATION EXAMPLES:",
            "• 3 models, 8 diseases = 3 specialized models",
            "• 1 model, 24 diseases = Single comprehensive model",
            "• More models = More specialization but more training time"
        ])

        plt.text(0.1, 0.95, "\n".join(legend_text), fontfamily='monospace',
                 fontsize=10, verticalalignment='top', linespacing=1.5)

        plt.tight_layout()
        plt.savefig(os.path.join(PATHS['base_output'], 'legend_guide_detailed.png'), dpi=300, bbox_inches='tight')
        plt.close()

    def print_statistics(self):
        if self.results_df is None:
            self.load_results()

        successful = self.results_df[self.results_df['status'] == 'success']

        print("\n" + "=" * 50)
        print("EXPERIMENT STATISTICS")
        print("=" * 50)

        # overall statistics
        print(f"Total configurations: {len(self.results_df)}")
        print(f"Successful runs: {len(successful)}")
        print(f"Success rate: {len(successful) / len(self.results_df) * 100:.1f}%")

        if len(successful) > 0:
            # best config
            best_idx = successful['accuracy'].idxmax()
            best_config = successful.loc[best_idx]

            print(f"\nBest Configuration:")
            print(f"  Models: {best_config['num_models']}")
            print(f"  Diseases per model: {best_config['diseases_per_model']}")
            print(f"  Voting: {best_config['voting_strategy']}")
            print(f"  Accuracy: {best_config['accuracy']:.3f}")
            print(f"  F1-Score: {best_config['f1_macro']:.3f}")
            print(f"  Training Time: {best_config['training_time']:.1f}s")

            # statistics by voting strategy
            print(f"\nPerformance by Voting Strategy:")
            voting_stats = successful.groupby('voting_strategy').agg({
                'accuracy': ['mean', 'std', 'max'],
                'f1_macro': ['mean', 'std', 'max'],
                'training_time': 'mean'
            }).round(3)
            print(voting_stats)

            # statistics by ensemble size
            print(f"\nPerformance by Ensemble Size:")
            ensemble_stats = successful.groupby('num_models').agg({
                'accuracy': ['mean', 'std', 'max'],
                'f1_macro': ['mean', 'std', 'max'],
                'training_time': 'mean'
            }).round(3)
            print(ensemble_stats)


def main():
    analyzer = ResultsAnalyzer()
    analyzer.load_results()
    analyzer.create_summary_plots()
    analyzer.print_statistics()


if __name__ == "__main__":
    main()
