"""
Inferential Statistics: Hypothesis Testing, A/B Testing, and Estimation
Comprehensive implementation of statistical inference techniques
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from typing import List, Tuple, Dict, Any
import warnings
warnings.filterwarnings('ignore')


# 1. HYPOTHESIS TESTING FRAMEWORK

class HypothesisTesting:
    """Comprehensive hypothesis testing implementations"""

    @staticmethod
    def one_sample_t_test():
        """One-sample t-test example"""

        print("🧪 One-Sample T-Test")
        print("-" * 25)

        # Example: Testing if the average height of students differs from national average
        np.random.seed(42)

        # National average height (null hypothesis)
        mu_0 = 170  # cm

        # Sample of student heights
        sample_heights = np.random.normal(172, 8, 50)  # Sample mean = 172cm

        # Perform t-test
        t_stat, p_value = stats.ttest_1samp(sample_heights, mu_0)

        print(f"Null hypothesis: μ = {mu_0} cm")
        print(f"Sample mean: {sample_heights.mean()".2f"} cm")
        print(f"Sample std: {sample_heights.std()".2f"} cm")
        print(f"t-statistic: {t_stat".4f"}")
        print(f"p-value: {p_value".4f"}")

        # Interpretation
        alpha = 0.05
        if p_value < alpha:
            print(f"\\n✅ Reject H₀ (p < {alpha})")
            print(f"Conclusion: Students' average height differs from {mu_0} cm")
        else:
            print(f"\\n❌ Fail to reject H₀ (p ≥ {alpha})")
            print(f"Conclusion: No evidence that students' height differs from {mu_0} cm")

        # Visualization
        plt.figure(figsize=(10, 6))
        plt.hist(sample_heights, bins=15, alpha=0.7, density=True, label='Sample Distribution')

        # Null hypothesis distribution
        x = np.linspace(150, 190, 100)
        null_dist = stats.norm.pdf(x, mu_0, sample_heights.std() / np.sqrt(len(sample_heights)))
        plt.plot(x, null_dist, 'r-', linewidth=2, label='Null Distribution')

        plt.axvline(sample_heights.mean(), color='blue', linestyle='--', linewidth=2,
                   label=f'Sample Mean: {sample_heights.mean()".1f"}')
        plt.axvline(mu_0, color='red', linestyle='--', linewidth=2,
                   label=f'Null Mean: {mu_0}')

        plt.title('One-Sample T-Test: Student Heights')
        plt.xlabel('Height (cm)')
        plt.ylabel('Density')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.show()

        return t_stat, p_value

    @staticmethod
    def two_sample_t_test():
        """Two-sample t-test (independent samples)"""

        print("\\n🧪 Two-Sample T-Test")
        print("-" * 25)

        # Example: Comparing test scores between two teaching methods
        np.random.seed(42)

        # Method A scores
        method_a = np.random.normal(75, 10, 40)

        # Method B scores (slightly better)
        method_b = np.random.normal(80, 10, 40)

        # Perform t-test
        t_stat, p_value = stats.ttest_ind(method_b, method_a)  # Note: order matters for direction

        print(f"Method A mean: {method_a.mean()".2f"}")
        print(f"Method B mean: {method_b.mean()".2f"}")
        print(f"Mean difference: {method_b.mean() - method_a.mean()".2f"}")
        print(f"t-statistic: {t_stat".4f"}")
        print(f"p-value: {p_value".4f"}")

        # Effect size (Cohen's d)
        pooled_std = np.sqrt(((len(method_a) - 1) * method_a.std()**2 +
                             (len(method_b) - 1) * method_b.std()**2) /
                            (len(method_a) + len(method_b) - 2))
        cohens_d = (method_b.mean() - method_a.mean()) / pooled_std

        print(f"Cohen's d: {cohens_d".4f"}")

        # Interpretation
        alpha = 0.05
        if p_value < alpha:
            effect_size_interp = "large" if abs(cohens_d) > 0.8 else "medium" if abs(cohens_d) > 0.5 else "small"
            print(f"\\n✅ Reject H₀ (p < {alpha})")
            print(f"Conclusion: Method B scores are significantly different from Method A")
            print(f"Effect size: {effect_size_interp} ({cohens_d".2f"})")
        else:
            print(f"\\n❌ Fail to reject H₀ (p ≥ {alpha})")
            print("Conclusion: No significant difference between methods")

        # Visualization
        plt.figure(figsize=(12, 5))

        plt.subplot(1, 2, 1)
        plt.hist(method_a, bins=15, alpha=0.7, label='Method A', density=True)
        plt.hist(method_b, bins=15, alpha=0.7, label='Method B', density=True)
        plt.title('Score Distributions by Method')
        plt.xlabel('Score')
        plt.ylabel('Density')
        plt.legend()
        plt.grid(True, alpha=0.3)

        plt.subplot(1, 2, 2)
        # Box plot for comparison
        data_to_plot = [method_a, method_b]
        plt.boxplot(data_to_plot, labels=['Method A', 'Method B'])
        plt.title('Box Plot Comparison')
        plt.ylabel('Score')
        plt.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.show()

        return t_stat, p_value, cohens_d

    @staticmethod
    def paired_t_test():
        """Paired t-test for dependent samples"""

        print("\\n🧪 Paired T-Test")
        print("-" * 20)

        # Example: Before and after treatment measurements
        np.random.seed(42)

        # Generate before and after scores (with treatment effect)
        n_subjects = 30
        baseline_scores = np.random.normal(70, 8, n_subjects)

        # Treatment effect: +5 points on average
        treatment_effect = 5 + np.random.normal(0, 3, n_subjects)
        post_treatment_scores = baseline_scores + treatment_effect

        # Perform paired t-test
        t_stat, p_value = stats.ttest_rel(post_treatment_scores, baseline_scores)

        print(f"Baseline mean: {baseline_scores.mean()".2f"}")
        print(f"Post-treatment mean: {post_treatment_scores.mean()".2f"}")
        print(f"Mean improvement: {post_treatment_scores.mean() - baseline_scores.mean()".2f"}")
        print(f"t-statistic: {t_stat".4f"}")
        print(f"p-value: {p_value".4f"}")

        # Interpretation
        alpha = 0.05
        if p_value < alpha:
            print(f"\\n✅ Reject H₀ (p < {alpha})")
            print("Conclusion: Treatment had a significant effect")
        else:
            print(f"\\n❌ Fail to reject H₀ (p ≥ {alpha})")
            print("Conclusion: No significant treatment effect")

        # Visualization
        plt.figure(figsize=(12, 5))

        plt.subplot(1, 2, 1)
        # Individual differences
        differences = post_treatment_scores - baseline_scores
        plt.hist(differences, bins=15, alpha=0.7, density=True)
        plt.axvline(0, color='red', linestyle='--', linewidth=2, label='No Effect')
        plt.axvline(differences.mean(), color='blue', linestyle='--', linewidth=2,
                   label=f'Mean Difference: {differences.mean()".2f"}')
        plt.title('Distribution of Score Changes')
        plt.xlabel('Score Change')
        plt.ylabel('Density')
        plt.legend()
        plt.grid(True, alpha=0.3)

        plt.subplot(1, 2, 2)
        # Scatter plot of before vs after
        plt.scatter(baseline_scores, post_treatment_scores, alpha=0.7)
        plt.plot([50, 90], [50, 90], 'r--', linewidth=2, label='No Change Line')
        plt.title('Before vs After Scores')
        plt.xlabel('Before Score')
        plt.ylabel('After Score')
        plt.legend()
        plt.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.show()

        return t_stat, p_value

    @staticmethod
    def chi_square_test():
        """Chi-square test for categorical data"""

        print("\\n🧪 Chi-Square Test")
        print("-" * 20)

        # Example: Testing association between gender and voting preference
        # Observed frequencies
        observed = np.array([
            [30, 20],  # Male: 30 voted A, 20 voted B
            [25, 35]   # Female: 25 voted A, 35 voted B
        ])

        # Perform chi-square test
        chi2_stat, p_value, dof, expected = stats.chi2_contingency(observed)

        print("Observed frequencies:")
        print("       Vote A  Vote B")
        print(f"Male     {observed[0,0]}      {observed[0,1]}")
        print(f"Female   {observed[1,0]}      {observed[1,1]}")
        print(f"\\nChi-square statistic: {chi2_stat".4f"}")
        print(f"p-value: {p_value".4f"}")
        print(f"Degrees of freedom: {dof}")
        print(f"Expected frequencies:\\n{expected}")

        # Interpretation
        alpha = 0.05
        if p_value < alpha:
            print(f"\\n✅ Reject H₀ (p < {alpha})")
            print("Conclusion: There is a significant association between gender and voting preference")
        else:
            print(f"\\n❌ Fail to reject H₀ (p ≥ {alpha})")
            print("Conclusion: No significant association between gender and voting preference")

        # Visualization
        plt.figure(figsize=(12, 5))

        plt.subplot(1, 2, 1)
        # Stacked bar chart
        categories = ['Male', 'Female']
        vote_a = [observed[0,0], observed[1,0]]
        vote_b = [observed[0,1], observed[1,1]]

        plt.bar(categories, vote_a, label='Vote A', alpha=0.7)
        plt.bar(categories, vote_b, bottom=vote_a, label='Vote B', alpha=0.7)
        plt.title('Voting Preferences by Gender')
        plt.ylabel('Number of Voters')
        plt.legend()
        plt.grid(True, alpha=0.3)

        plt.subplot(1, 2, 2)
        # Heatmap of observed vs expected
        diff = observed - expected
        sns.heatmap(diff, annot=True, cmap='coolwarm', center=0,
                   xticklabels=['Vote A', 'Vote B'],
                   yticklabels=['Male', 'Female'])
        plt.title('Observed - Expected Frequencies')

        plt.tight_layout()
        plt.show()

        return chi2_stat, p_value, dof

    @staticmethod
    def anova_test():
        """One-way ANOVA test"""

        print("\\n🧪 One-Way ANOVA")
        print("-" * 18)

        # Example: Testing if different fertilizers affect plant growth
        np.random.seed(42)

        # Three fertilizer groups
        fertilizer_a = np.random.normal(20, 3, 30)  # Mean = 20
        fertilizer_b = np.random.normal(22, 3, 30)  # Mean = 22
        fertilizer_c = np.random.normal(25, 3, 30)  # Mean = 25

        # Perform ANOVA
        f_stat, p_value = stats.f_oneway(fertilizer_a, fertilizer_b, fertilizer_c)

        print(f"Fertilizer A mean: {fertilizer_a.mean()".2f"} cm")
        print(f"Fertilizer B mean: {fertilizer_b.mean()".2f"} cm")
        print(f"Fertilizer C mean: {fertilizer_c.mean()".2f"} cm")
        print(f"F-statistic: {f_stat".4f"}")
        print(f"p-value: {p_value".4f"}")

        # Interpretation
        alpha = 0.05
        if p_value < alpha:
            print(f"\\n✅ Reject H₀ (p < {alpha})")
            print("Conclusion: At least one fertilizer produces significantly different growth")
        else:
            print(f"\\n❌ Fail to reject H₀ (p ≥ {alpha})")
            print("Conclusion: No significant difference between fertilizers")

        # Post-hoc analysis (Tukey's HSD would be done here in practice)

        # Visualization
        plt.figure(figsize=(10, 6))

        data_to_plot = [fertilizer_a, fertilizer_b, fertilizer_c]
        labels = ['Fertilizer A', 'Fertilizer B', 'Fertilizer C']

        plt.boxplot(data_to_plot, labels=labels)
        plt.title('Plant Growth by Fertilizer Type')
        plt.ylabel('Growth (cm)')
        plt.grid(True, alpha=0.3)

        # Add means
        means = [np.mean(data) for data in data_to_plot]
        for i, mean_val in enumerate(means):
            plt.text(i + 1, mean_val + 0.5, f'μ={mean_val".1f"}', ha='center', fontweight='bold')

        plt.show()

        return f_stat, p_value


# 2. A/B TESTING FRAMEWORK

class ABTesting:
    """Comprehensive A/B testing implementation"""

    @staticmethod
    def power_analysis():
        """Statistical power analysis for A/B test design"""

        print("\\n⚡ Power Analysis for A/B Testing")
        print("-" * 40)

        # Parameters for power analysis
        alpha = 0.05  # Significance level
        power = 0.8   # Desired power (1 - β)
        effect_size = 0.2  # Small effect size (Cohen's d)

        # Calculate required sample size
        # Using statsmodels for more accurate calculation
        from statsmodels.stats.power import tt_solve_power

        required_n = tt_solve_power(effect_size=effect_size, alpha=alpha, power=power, alternative='two-sided')

        print(f"Significance level (α): {alpha}")
        print(f"Desired power (1-β): {power}")
        print(f"Effect size (Cohen's d): {effect_size}")
        print(f"Required sample size per group: {required_n".0f"}")

        # Visualize power curve
        effect_sizes = np.linspace(0.1, 0.5, 20)
        sample_sizes = [tt_solve_power(effect_size=es, alpha=alpha, power=power) for es in effect_sizes]

        plt.figure(figsize=(10, 6))
        plt.plot(effect_sizes, sample_sizes, 'b-', linewidth=2)
        plt.scatter([effect_size], [required_n], color='red', s=100, zorder=5,
                   label=f'Our Effect Size ({effect_size})')
        plt.title('Sample Size Requirements vs Effect Size')
        plt.xlabel('Effect Size (Cohen\\'s d)')
        plt.ylabel('Required Sample Size per Group')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.show()

        return required_n

    @staticmethod
    def simulate_ab_test():
        """Simulate a complete A/B test"""

        print("\\n🎯 A/B Test Simulation")
        print("-" * 25)

        # A/B test parameters
        n_users_per_group = 1000
        baseline_conversion_rate = 0.15  # 15% conversion in control
        lift = 0.1  # 10% improvement in treatment
        treatment_conversion_rate = baseline_conversion_rate * (1 + lift)

        print(f"Control conversion rate: {baseline_conversion_rate}")
        print(f"Treatment conversion rate: {treatment_conversion_rate}")
        print(f"Expected lift: {lift*100}%")
        print(f"Sample size per group: {n_users_per_group}")

        # Simulate data
        np.random.seed(42)

        control_conversions = np.random.binomial(1, baseline_conversion_rate, n_users_per_group)
        treatment_conversions = np.random.binomial(1, treatment_conversion_rate, n_users_per_group)

        # Calculate results
        control_rate = control_conversions.mean()
        treatment_rate = treatment_conversions.mean()
        observed_lift = (treatment_rate - control_rate) / control_rate

        # Statistical test
        # Use z-test for proportions (more appropriate for large samples)
        from statsmodels.stats.proportion import proportions_ztest

        count = np.array([treatment_conversions.sum(), control_conversions.sum()])
        nobs = np.array([n_users_per_group, n_users_per_group])

        z_stat, p_value = proportions_ztest(count, nobs, alternative='larger')

        print(f"\\nResults:")
        print(f"Control observed rate: {control_rate".4f"}")
        print(f"Treatment observed rate: {treatment_rate".4f"}")
        print(f"Observed lift: {observed_lift".2%"}")
        print(f"Z-statistic: {z_stat".4f"}")
        print(f"p-value: {p_value".4f"}")

        # Interpretation
        alpha = 0.05
        if p_value < alpha:
            print(f"\\n✅ Significant result (p < {alpha})")
            print(f"Conclusion: Treatment group has significantly higher conversion rate")
        else:
            print(f"\\n❌ Not significant (p ≥ {alpha})")
            print("Conclusion: No significant difference between groups")

        # Visualization
        plt.figure(figsize=(12, 5))

        plt.subplot(1, 2, 1)
        # Conversion rates
        groups = ['Control', 'Treatment']
        rates = [control_rate, treatment_rate]
        plt.bar(groups, rates, color=['blue', 'green'], alpha=0.7)
        plt.title('Conversion Rates by Group')
        plt.ylabel('Conversion Rate')
        plt.ylim(0, max(rates) * 1.2)

        # Add value labels
        for i, rate in enumerate(rates):
            plt.text(i, rate + 0.01, f'{rate".3f"}', ha='center', fontweight='bold')

        plt.grid(True, alpha=0.3)

        plt.subplot(1, 2, 2)
        # Confidence intervals for proportions
        from scipy.stats import norm

        # Wilson score interval (better for proportions)
        def wilson_interval(success, n, alpha=0.05):
            p = success / n
            z = norm.ppf(1 - alpha/2)
            denominator = 1 + z**2/n
            centre = (p + z**2/(2*n)) / denominator
            margin = z * np.sqrt(p*(1-p)/n + z**2/(4*n**2)) / denominator
            return centre - margin, centre + margin

        control_ci = wilson_interval(control_conversions.sum(), n_users_per_group)
        treatment_ci = wilson_interval(treatment_conversions.sum(), n_users_per_group)

        plt.errorbar(['Control'], [control_rate], yerr=[[control_rate - control_ci[0]], [control_ci[1] - control_rate]],
                    fmt='o', capsize=5, color='blue', label='Control')
        plt.errorbar(['Treatment'], [treatment_rate], yerr=[[treatment_rate - treatment_ci[0]], [treatment_ci[1] - treatment_rate]],
                    fmt='o', capsize=5, color='green', label='Treatment')

        plt.title('Conversion Rates with 95% Confidence Intervals')
        plt.ylabel('Conversion Rate')
        plt.legend()
        plt.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.show()

        return p_value < alpha


# 3. ESTIMATION METHODS

class EstimationMethods:
    """Maximum Likelihood Estimation and Bootstrap Methods"""

    @staticmethod
    def maximum_likelihood_estimation():
        """MLE for normal distribution parameters"""

        print("\\n📈 Maximum Likelihood Estimation")
        print("-" * 35)

        # Generate sample data
        np.random.seed(42)
        true_mu = 5
        true_sigma = 2
        sample = np.random.normal(true_mu, true_sigma, 100)

        print(f"True μ: {true_mu}")
        print(f"True σ: {true_sigma}")

        # MLE for normal distribution
        mu_mle = sample.mean()
        sigma_mle = sample.std()

        print(f"\\nMLE Results:")
        print(f"μ̂ = {mu_mle".4f"}")
        print(f"σ̂ = {sigma_mle".4f"}")

        # For normal distribution, MLE is the same as sample mean and std
        print(f"Bias in μ̂: {mu_mle - true_mu".4f"}")
        print(f"Bias in σ̂: {sigma_mle - true_sigma".4f"}")

        # Visualization
        plt.figure(figsize=(12, 5))

        plt.subplot(1, 2, 1)
        plt.hist(sample, bins=20, density=True, alpha=0.7, label='Sample Data')

        # True distribution
        x = np.linspace(0, 10, 100)
        true_pdf = stats.norm.pdf(x, true_mu, true_sigma)
        plt.plot(x, true_pdf, 'r-', linewidth=2, label='True Distribution')

        # MLE distribution
        mle_pdf = stats.norm.pdf(x, mu_mle, sigma_mle)
        plt.plot(x, mle_pdf, 'g--', linewidth=2, label='MLE Distribution')

        plt.title('MLE for Normal Distribution Parameters')
        plt.xlabel('Value')
        plt.ylabel('Density')
        plt.legend()
        plt.grid(True, alpha=0.3)

        plt.subplot(1, 2, 2)
        # Parameter estimates vs sample size
        sample_sizes = [10, 30, 100, 300]
        mu_estimates = []
        sigma_estimates = []

        for n in sample_sizes:
            sample_n = np.random.normal(true_mu, true_sigma, n)
            mu_estimates.append(sample_n.mean())
            sigma_estimates.append(sample_n.std())

        plt.plot(sample_sizes, mu_estimates, 'bo-', label='μ̂', linewidth=2)
        plt.axhline(true_mu, color='r', linestyle='--', linewidth=2, label=f'True μ = {true_mu}')

        plt.title('Parameter Estimates vs Sample Size')
        plt.xlabel('Sample Size')
        plt.ylabel('Parameter Estimate')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.yscale('linear')

        plt.tight_layout()
        plt.show()

        return mu_mle, sigma_mle

    @staticmethod
    def bootstrap_methods():
        """Bootstrap resampling for uncertainty quantification"""

        print("\\n🔄 Bootstrap Methods")
        print("-" * 20)

        # Generate sample data
        np.random.seed(42)
        sample = np.random.normal(100, 15, 50)  # IQ scores

        print(f"Sample size: {len(sample)}")
        print(f"Sample mean: {sample.mean()".2f"}")
        print(f"Sample std: {sample.std()".2f"}")

        # Bootstrap resampling
        n_bootstrap = 1000
        bootstrap_means = []

        for _ in range(n_bootstrap):
            # Resample with replacement
            bootstrap_sample = np.random.choice(sample, size=len(sample), replace=True)
            bootstrap_means.append(bootstrap_sample.mean())

        bootstrap_means = np.array(bootstrap_means)

        # Calculate bootstrap statistics
        bootstrap_mean = bootstrap_means.mean()
        bootstrap_std = bootstrap_means.std()

        # Bootstrap confidence interval
        alpha = 0.05
        lower_percentile = alpha / 2 * 100
        upper_percentile = (1 - alpha / 2) * 100

        bootstrap_ci = np.percentile(bootstrap_means, [lower_percentile, upper_percentile])

        print(f"\\nBootstrap Results:")
        print(f"Bootstrap mean: {bootstrap_mean".2f"}")
        print(f"Bootstrap std: {bootstrap_std".2f"}")
        print(f"Bootstrap 95% CI: ({bootstrap_ci[0]".2f"}, {bootstrap_ci[1]".2f"})")

        # Traditional confidence interval for comparison
        traditional_ci = stats.t.interval(0.95, len(sample)-1, loc=sample.mean(), scale=stats.sem(sample))
        print(f"Traditional 95% CI: ({traditional_ci[0]".2f"}, {traditional_ci[1]".2f"})")

        # Visualization
        plt.figure(figsize=(12, 5))

        plt.subplot(1, 2, 1)
        plt.hist(bootstrap_means, bins=30, density=True, alpha=0.7)
        plt.axvline(sample.mean(), color='red', linestyle='--', linewidth=2, label='Sample Mean')
        plt.axvline(bootstrap_ci[0], color='green', linestyle='--', linewidth=2, label='95% CI')
        plt.axvline(bootstrap_ci[1], color='green', linestyle='--', linewidth=2)
        plt.title('Bootstrap Distribution of Sample Means')
        plt.xlabel('Mean Value')
        plt.ylabel('Density')
        plt.legend()
        plt.grid(True, alpha=0.3)

        plt.subplot(1, 2, 2)
        # Bootstrap vs traditional CI comparison
        methods = ['Bootstrap', 'Traditional']
        ci_widths = [bootstrap_ci[1] - bootstrap_ci[0], traditional_ci[1] - traditional_ci[0]]

        plt.bar(methods, ci_widths, color=['blue', 'orange'], alpha=0.7)
        plt.title('Confidence Interval Width Comparison')
        plt.ylabel('Interval Width')
        plt.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.show()

        return bootstrap_means, bootstrap_ci


# 4. COMPREHENSIVE EXAMPLE

def comprehensive_statistical_analysis():
    """Complete statistical analysis workflow"""

    print("\\n📊 Comprehensive Statistical Analysis")
    print("=" * 45)

    # Generate synthetic dataset for analysis
    np.random.seed(42)
    n = 200

    # Create groups with different means
    group_a = np.random.normal(100, 10, n//2)  # Control group
    group_b = np.random.normal(105, 10, n//2)  # Treatment group (higher mean)
    group_c = np.random.normal(110, 10, n//2)  # Another treatment group

    # Combine into dataset
    data = {
        'value': np.concatenate([group_a, group_b, group_c]),
        'group': ['A'] * (n//2) + ['B'] * (n//2) + ['C'] * (n//2)
    }

    df = pd.DataFrame(data)

    print(f"Dataset size: {len(df)}")
    print(f"Groups: {df['group'].unique()}")

    # Summary statistics
    print("\\nSummary Statistics:")
    summary = df.groupby('group')['value'].describe()
    print(summary)

    # ANOVA test
    groups_data = [df[df['group'] == group]['value'].values for group in ['A', 'B', 'C']]
    f_stat, p_value = stats.f_oneway(*groups_data)

    print(f"\\nANOVA Results:")
    print(f"F-statistic: {f_stat".4f"}")
    print(f"p-value: {p_value".4f"}")

    if p_value < 0.05:
        print("✅ Significant difference between groups")

        # Post-hoc pairwise comparisons
        print("\\nPairwise T-Tests:")
        from itertools import combinations

        for group1, group2 in combinations(['A', 'B', 'C'], 2):
            data1 = df[df['group'] == group1]['value']
            data2 = df[df['group'] == group2]['value']
            t_stat, p_val = stats.ttest_ind(data1, data2)
            print(f"{group1} vs {group2}: t={t_stat".4f"}, p={p_val".4f"}")
    else:
        print("❌ No significant difference between groups")

    # Visualization
    plt.figure(figsize=(15, 10))

    plt.subplot(2, 3, 1)
    sns.boxplot(data=df, x='group', y='value')
    plt.title('Box Plot by Group')

    plt.subplot(2, 3, 2)
    sns.violinplot(data=df, x='group', y='value')
    plt.title('Violin Plot by Group')

    plt.subplot(2, 3, 3)
    for group in ['A', 'B', 'C']:
        group_data = df[df['group'] == group]['value']
        plt.hist(group_data, alpha=0.7, label=f'Group {group}', density=True, bins=15)
    plt.title('Overlapping Histograms')
    plt.legend()

    plt.subplot(2, 3, 4)
    # Q-Q plot for normality check
    stats.probplot(df['value'], dist="norm", plot=plt)
    plt.title('Q-Q Plot: Overall Data')

    plt.subplot(2, 3, 5)
    # Residual plot after fitting overall mean
    overall_mean = df['value'].mean()
    residuals = df['value'] - overall_mean
    plt.scatter(df.index, residuals, alpha=0.6)
    plt.axhline(0, color='red', linestyle='--')
    plt.title('Residual Plot')
    plt.xlabel('Index')
    plt.ylabel('Residual')

    plt.subplot(2, 3, 6)
    # Effect sizes between groups
    means = [df[df['group'] == group]['value'].mean() for group in ['A', 'B', 'C']]
    overall_std = df['value'].std()

    cohens_d_ab = (means[1] - means[0]) / overall_std
    cohens_d_ac = (means[2] - means[0]) / overall_std
    cohens_d_bc = (means[2] - means[1]) / overall_std

    effect_sizes = [cohens_d_ab, cohens_d_ac, cohens_d_bc]
    pairs = ['A vs B', 'A vs C', 'B vs C']

    plt.bar(pairs, effect_sizes, color=['blue', 'green', 'orange'], alpha=0.7)
    plt.axhline(0.2, color='red', linestyle='--', label='Small effect (0.2)')
    plt.axhline(0.5, color='red', linestyle='--', label='Medium effect (0.5)')
    plt.axhline(0.8, color='red', linestyle='--', label='Large effect (0.8)')
    plt.title('Effect Sizes (Cohen\\'s d)')
    plt.ylabel('Effect Size')
    plt.xticks(rotation=45)
    plt.legend()
    plt.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.show()

    return df


# 5. MAIN DEMONSTRATION

def main():
    """Run all statistical inference demonstrations"""

    print("📈 INFERENTIAL STATISTICS DEMONSTRATION")
    print("=" * 50)

    # 1. Hypothesis Testing
    print("\\n1. HYPOTHESIS TESTING")
    print("-" * 25)

    HypothesisTesting.one_sample_t_test()
    HypothesisTesting.two_sample_t_test()
    HypothesisTesting.paired_t_test()
    HypothesisTesting.chi_square_test()
    HypothesisTesting.anova_test()

    # 2. A/B Testing
    print("\\n2. A/B TESTING FRAMEWORK")
    print("-" * 25)

    required_sample_size = ABTesting.power_analysis()
    ab_test_result = ABTesting.simulate_ab_test()

    # 3. Estimation Methods
    print("\\n3. ESTIMATION METHODS")
    print("-" * 20)

    mu_mle, sigma_mle = EstimationMethods.maximum_likelihood_estimation()
    bootstrap_means, bootstrap_ci = EstimationMethods.bootstrap_methods()

    # 4. Comprehensive Analysis
    print("\\n4. COMPREHENSIVE ANALYSIS")
    print("-" * 25)

    df = comprehensive_statistical_analysis()

    print("\\n✅ Inferential Statistics demonstration complete!")
    print("\\nKey takeaways:")
    print("• Hypothesis testing helps us make decisions about populations from samples")
    print("• A/B testing requires careful power analysis and sample size calculation")
    print("• MLE provides efficient parameter estimates for known distributions")
    print("• Bootstrap methods give us robust uncertainty quantification")
    print("• Always consider effect sizes, not just statistical significance")


if __name__ == "__main__":
    main()
