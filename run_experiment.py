from experiment_runner import ExperimentRunner
from results_analyzer import ResultsAnalyzer


def main():
    print("=" * 50)

    # run the experiment
    runner = ExperimentRunner()
    runner.run_full_sweep()

    # analyze results
    analyzer = ResultsAnalyzer()
    analyzer.load_results()
    analyzer.create_summary_plots()
    analyzer.print_statistics()


if __name__ == "__main__":
    main()