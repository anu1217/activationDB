import numpy as np
import yaml
import matplotlib.pyplot as plt
from scipy.stats import ecdf
from calculate_nuclide_error import prep_arrays_for_measures, create_error_measures
from pathlib import Path
import argparse


def make_plotting_errors(scoring_metric, err_measures):
    if scoring_metric == "child_sum_ratio":
        measure_error = np.abs(err_measures['child_sum_ratio'] - 1)

    elif scoring_metric == "norm_abs_diff":
        measure_error = err_measures['norm_abs_diff']

    elif scoring_metric == "cosine_similarity":
        measure_error = 1 - err_measures[
            'cosine_similarity']  # Number densities cannot be negative, so this is a measure \
        # of the deviation from the ideal value of cosine_similarity=1

    elif scoring_metric == "norm_rel_diff":
        measure_error = err_measures['norm_rel_diff']

    elif scoring_metric == "child_ratio_vectors":
        measure_error = np.abs(err_measures['child_ratio_vectors'] - 1)   

    elif scoring_metric == "rel_diff_vectors":
        measure_error = np.abs(err_measures['rel_diff_vectors'])

    elif scoring_metric == "abs_diff_vectors":
        measure_error = np.abs(err_measures['abs_diff_vectors'])

    elif scoring_metric == "abs_diff_cos_errors":
        measure_error = np.abs(err_measures['abs_diff_cos_errors'])    
    return measure_error


def make_x_label_strings(scoring_metric):
    if scoring_metric == "child_sum_ratio":
        x_label_string = r'$|\mathrm{Child\ Sum \ Ratio} - 1|$'
    elif scoring_metric == "norm_abs_diff":
        x_label_string = r'$\mathrm{Norm\ Absolute\ Difference}$'
    elif scoring_metric == "cosine_similarity":
        x_label_string = r'$\mathrm{1 - Cosine\ Similarity}$'
    elif scoring_metric == "norm_rel_diff":
        x_label_string = r'$\mathrm{Norm\ Relative\ Difference}$'
    elif scoring_metric == "child_ratio_vectors":
        x_label_string = r'$\mathrm{Ratio\ of\ Relative\ Predicted\ Child\ Density\ to\ True\ Child\ Density}$'    
    elif scoring_metric == "rel_diff_vectors":
        x_label_string = r'$\mathrm{Relative\ Difference\ per\ Nuclide}$'    
    elif scoring_metric == "abs_diff_vectors":
        x_label_string = r'$\mathrm{Absolute\ Difference\ per\ Nuclide}$'    
    elif scoring_metric == "abs_diff_cos_errors":
        x_label_string = r'$\mathrm{Absolute\ Difference\ / Cosine\ Similarity\  per\ Nuclide}'    
    return x_label_string


def make_step_plots(plot_label,
                    x_label_string,
                    y_label_string,
                    title_str,
                    plot_path_name,
                    log_x=False,
                    log_y=False,
                    step_axes=None):
    if step_axes is not None:
        plt.figure()
        plt.step(*step_axes, where='post', label=plot_label)
    if log_x:
        plt.xscale('log')
    if log_y:
        plt.yscale('log')    
    plt.xlabel(x_label_string)
    plt.ylabel(y_label_string, fontsize=8)
    plt.title(title_str)
    plt.grid(True)
    plt.tight_layout()
    plt.legend(loc='best', fontsize=5)
    plt.savefig(plot_path_name)
    plt.close()


def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        '--yaml',
        '-y',
        default="prep_sql_for_ml_model.yaml",
        help="Path (str) to YAML containing information used to train models")

    parser.add_argument(
        '--plot_folder',
        '-f',
        default="knn_joblib_npz_pre_approximation_measures_plots",
        help="Path (str) to folder all plots will be saved to")

    parser.add_argument(
        '--parent_nuc',
        '-n',
        type=str,
        required=True,
        help="Parent nuclide (str) to plot results for. The chemical symbol and mass number must be" \
        "separated either by a colon or hyphen (-)")

    args = parser.parse_args()

    return args


def read_yaml(yaml_arg):
    '''
    input:
        yaml_arg : output of parse_args() corresponding to
                   args.model_training_yaml
    '''

    with open(yaml_arg, 'r') as yaml_file:
        inputs = yaml.safe_load(yaml_file)

    return inputs


def main():
    args = parse_args()
    yaml_arg = args.yaml
    plot_folder = args.plot_folder
    inputs = read_yaml(yaml_arg)

    for scoring_metric in [
            "child_sum_ratio", "norm_abs_diff", "cosine_similarity",
            "norm_rel_diff"
    ]:
        parent_nuc = args.parent_nuc
        with open('prep_sql_for_ml_model.yaml', 'r') as yaml_file:
            inputs = yaml.safe_load(yaml_file)
        filename = f"{parent_nuc}_knn_{scoring_metric}_test_results.npz"
        with np.load(filename) as data:
            # Y_test is already filtered by nonzero_child_indices, and \
            # by construction Y_pred has the same size as Y_test
            true_densities = np.array(data['Y_test'])
            predicted_densities = np.array(data['Y_pred'])
            nonzero_child_indices = data['nonzero_child_indices']
            X_ref = np.array(data['X_test'])
        child_nucs = inputs['child_nucs']
        retained_child_nucs = [
            child_nucs[nonzero_idx] for nonzero_idx in nonzero_child_indices
        ]
        parent_nuc = parent_nuc.replace(":", "-")
        response_sum_p_removed, rel_sample_responses_p_removed = prep_arrays_for_measures(
            parent_nuc, retained_child_nucs, predicted_densities,
            true_densities)
        err_measures = create_error_measures(response_sum_p_removed,
                                             rel_sample_responses_p_removed)
    
        measure_error = make_plotting_errors(scoring_metric, err_measures)
        nan_count = np.count_nonzero(~np.isfinite(err_measures[scoring_metric]))
        nan_fraction = nan_count / (err_measures[scoring_metric]).size
        print(f'{scoring_metric}: {nan_count} NaN values '
        f'({nan_fraction:.4%})')
        ecdf_valid_mask = np.isfinite(measure_error)
        #measure_error = measure_error[ecdf_valid_mask] # leads to incorrect indexing
        ecdf_measure = ecdf(measure_error[ecdf_valid_mask])


        step_axes = [[
            ecdf_measure.cdf.quantiles, ecdf_measure.cdf.probabilities
        ]]

        x_label_string = make_x_label_strings(scoring_metric)
        y_label_strings = [
            'Cumulative fraction of samples'
        ]

        title_strs = [
            f'{parent_nuc} {scoring_metric} Error ECDF'
        ]

        plot_path_names = [
            Path(f'{plot_folder}/{parent_nuc}_{scoring_metric}_sample_ecdf.png'
                 )
        ]

        for y_label_string, title_str, plot_path_name, step_axis_list in zip(
                y_label_strings, title_strs, plot_path_names, step_axes):
            make_step_plots(f'{scoring_metric} ECDF',
                            x_label_string,
                            y_label_string,
                            title_str,
                            plot_path_name,
                            log_x=None,
                            log_y=False,
                            step_axes=step_axis_list)
            log_x_plot_path_name = plot_path_name.with_stem(
                plot_path_name.stem + '_log_x')
            make_step_plots(
                f'{scoring_metric} Overall Number-Density Weighted ECDF',
                x_label_string,
                y_label_string,
                title_str,
                log_x_plot_path_name,
                log_x=True,
                log_y=False,
                step_axes=step_axis_list)
            
        secondary_metric_dict = {"child_sum_ratio" : "child_ratio_vectors",
                                 "norm_rel_diff" : "rel_diff_vectors",
                                 "norm_abs_diff" : "abs_diff_vectors"}

        finite_measure_error = measure_error[ecdf_valid_mask]
        mean_error = np.mean(finite_measure_error)
        std_error = np.std(finite_measure_error)

        if scoring_metric not in secondary_metric_dict:
            continue
        else:
            secondary_metric = secondary_metric_dict[scoring_metric]
            error_vectors = make_plotting_errors(secondary_metric, err_measures)
            sec_nan_count = np.count_nonzero(~np.isfinite(error_vectors))
            sec_nan_fraction = sec_nan_count / error_vectors.size

            print(f'{secondary_metric}: {sec_nan_count} NaN values '
                f'({sec_nan_fraction:.4%} of total)')

            true_densities_p_removed = np.delete(
                            true_densities, retained_child_nucs.index(parent_nuc), axis=1)

            for threshold_type in ['95_percentile', '1_sigma', '2_sigma']:

                if threshold_type == '95_percentile':
                    high_error = np.quantile(finite_measure_error, 0.95)
                    threshold_label = '95_percentile'
                elif threshold_type == '1_sigma':
                    high_error = mean_error + std_error
                    threshold_label = '1_sigma'
                elif threshold_type == '2_sigma':
                    high_error = mean_error + 2 * std_error
                    threshold_label = '2_sigma'

                high_error_indices = np.where(
                    ecdf_valid_mask & (measure_error > high_error)
                )[0]

                print(f'{scoring_metric}, {threshold_label} > with high error threshold {high_error}: '
                    f'{len(high_error_indices)} samples '
                    f'({len(high_error_indices) / len(finite_measure_error):.2%})')

                if len(high_error_indices) == 0:
                    continue

                np.random.seed(42)
                high_error_indices = np.random.choice(
                    high_error_indices,
                    min(20, len(high_error_indices)),
                    replace=False
                )
                
                high_error_X = X_ref[high_error_indices]
                high_error_measure_errors = measure_error[high_error_indices]
                input_list = ['t_irr', 'avg_flux_mag']
                for feature_name in input_list:

                    plt.figure()
                    plt.scatter(
                        high_error_X[:, input_list.index(feature_name)],
                        high_error_measure_errors
                    )

                    plt.xlabel(feature_name)
                    plt.ylabel(f'{scoring_metric} Error')
                    plt.title(
                        f'{parent_nuc} {scoring_metric} Error vs {feature_name} '
                        f'({threshold_label})'
                    )
                    plt.grid(True)
                    plt.tight_layout()

                    plot_path_name = Path(
                        f'{plot_folder}/{parent_nuc}_{scoring_metric}_'
                        f'{threshold_label}_high_error_vs_{feature_name}.png'
                    )

                    plt.savefig(plot_path_name)
                    plt.close()
                
                high_error_vectors = error_vectors[high_error_indices]
                plot_sec_nan_count = np.count_nonzero(np.isnan(high_error_vectors))
                plot_sec_nan_fraction = plot_sec_nan_count / high_error_vectors.size

                print(f'{secondary_metric}, {threshold_label}: {plot_sec_nan_count} NaN values in Plotting '
                    f'({plot_sec_nan_fraction:.4%} of total)')
                high_error_true_densities = true_densities_p_removed[high_error_indices]

                assert high_error_true_densities.shape[1] == high_error_vectors.shape[1]

                plt.figure()
                for high_error_idx, high_error_vector in enumerate(high_error_vectors):
                    high_error_density_vector = high_error_true_densities[high_error_idx]
                    finite_vector_mask = np.isfinite(high_error_vector)

                    finite_high_error_vector = high_error_vector[finite_vector_mask]
                    finite_high_error_density_vector = high_error_density_vector[finite_vector_mask]

                    if finite_high_error_vector.size == 0:
                        continue

                    sorted_high_error_indices = np.argsort(finite_high_error_vector)
                    sorted_high_errors = finite_high_error_vector[sorted_high_error_indices]
                    sorted_high_error_densities = finite_high_error_density_vector[sorted_high_error_indices]
                    sample_total_true_high_error_densities = np.sum(sorted_high_error_densities)

                    if sample_total_true_high_error_densities == 0:
                        continue

                    cumulative_high_error_density_fraction = (
                        np.cumsum(sorted_high_error_densities) /
                        sample_total_true_high_error_densities
                    )

                    high_error_step_axes = [
                        sorted_high_errors,
                        cumulative_high_error_density_fraction
                    ]
                    high_error_x_label_string = make_x_label_strings(secondary_metric)
                    high_error_y_label_string = (
                        f'Cumulative fraction of number density for samples '
                        f'with high {scoring_metric} error'
                    )
                    high_error_title_str = (
                        f'{parent_nuc} {secondary_metric} '
                        f'{threshold_label} Number-Density Weighted ECDF'
                    )
                    high_error_log_xy_plot_path_name = Path(
                        f'{plot_folder}/{parent_nuc}_{secondary_metric}_'
                        f'{threshold_label}_high_error_samples_weighted_ecdf_log_xy.png'
                    )

                    plt.step(*high_error_step_axes, where='post',
                             label=f'{high_error_idx} high_error_weighted_ecdf')

                make_step_plots(
                    None,
                    high_error_x_label_string,
                    high_error_y_label_string,
                    high_error_title_str,
                    high_error_log_xy_plot_path_name,
                    log_x=True,
                    log_y=True,
                    step_axes=None
                )


if __name__ == "__main__":
    main()