"""
Probability Foundations: Distributions, Bayes' Theorem, and Core Theorems
Comprehensive implementation of probability concepts with practical examples
"""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from typing import List, Tuple, Dict, Any
import math


# 1. PROBABILITY DISTRIBUTIONS

class ProbabilityDistributions:
    """Implementation of key probability distributions"""

    @staticmethod
    def normal_distribution(mean: float = 0, std: float = 1, size: int = 1000) -> np.ndarray:
        """Generate samples from normal distribution"""
        return np.random.normal(mean, std, size)

    @staticmethod
    def plot_normal_distributions():
        """Visualize normal distributions with different parameters"""

        plt.figure(figsize=(15, 10))

        # Different means
        plt.subplot(2, 3, 1)
        for mean in [-2, 0, 2]:
            data = ProbabilityDistributions.normal_distribution(mean, 1, 1000)
            sns.histplot(data, kde=True, label=f'μ={mean}', alpha=0.7)
        plt.title('Normal Distribution: Different Means')
        plt.xlabel('Value')
        plt.ylabel('Density')
        plt.legend()

        # Different standard deviations
        plt.subplot(2, 3, 2)
        for std in [0.5, 1, 2]:
            data = ProbabilityDistributions.normal_distribution(0, std, 1000)
            sns.histplot(data, kde=True, label=f'σ={std}', alpha=0.7)
        plt.title('Normal Distribution: Different Standard Deviations')
        plt.xlabel('Value')
        plt.ylabel('Density')
        plt.legend()

        # Standard normal vs normal
        plt.subplot(2, 3, 3)
        standard_normal = np.random.standard_normal(1000)
        normal_50_10 = ProbabilityDistributions.normal_distribution(50, 10, 1000)
        sns.histplot(standard_normal, kde=True, label='Standard Normal (μ=0, σ=1)', alpha=0.7)
        sns.histplot(normal_50_10, kde=True, label='Normal (μ=50, σ=10)', alpha=0.7)
        plt.title('Standard Normal vs Normal Distribution')
        plt.xlabel('Value')
        plt.ylabel('Density')
        plt.legend()

        # Q-Q plot
        plt.subplot(2, 3, 4)
        stats.probplot(ProbabilityDistributions.normal_distribution(0, 1, 1000), dist="norm", plot=plt)
        plt.title('Q-Q Plot: Normal Distribution')

        # Cumulative distribution
        plt.subplot(2, 3, 5)
        x = np.linspace(-4, 4, 100)
        y = stats.norm.cdf(x, 0, 1)
        plt.plot(x, y, 'b-', linewidth=2)
        plt.title('Normal Distribution CDF')
        plt.xlabel('x')
        plt.ylabel('P(X ≤ x)')
        plt.grid(True)

        # PDF vs CDF comparison
        plt.subplot(2, 3, 6)
        x = np.linspace(-4, 4, 100)
        pdf = stats.norm.pdf(x, 0, 1)
        cdf = stats.norm.cdf(x, 0, 1)
        plt.plot(x, pdf, 'r-', label='PDF', linewidth=2)
        plt.plot(x, cdf, 'b-', label='CDF', linewidth=2)
        plt.title('PDF vs CDF')
        plt.xlabel('x')
        plt.ylabel('Probability')
        plt.legend()
        plt.grid(True)

        plt.tight_layout()
        plt.show()

    @staticmethod
    def poisson_distribution(lambda_param: float = 3, size: int = 1000) -> np.ndarray:
        """Generate samples from Poisson distribution"""
        return np.random.poisson(lambda_param, size)

    @staticmethod
    def plot_poisson_distributions():
        """Visualize Poisson distributions"""

        plt.figure(figsize=(12, 8))

        lambda_values = [1, 3, 5, 8]

        for i, lambda_val in enumerate(lambda_values):
            plt.subplot(2, 2, i + 1)

            # Generate data
            data = ProbabilityDistributions.poisson_distribution(lambda_val, 1000)

            # Plot histogram and PMF
            plt.hist(data, bins=np.arange(-0.5, max(data) + 1.5, 1),
                    density=True, alpha=0.7, label='Empirical')

            # Theoretical PMF
            x_theory = np.arange(0, max(data) + 1)
            pmf_theory = stats.poisson.pmf(x_theory, lambda_val)
            plt.plot(x_theory, pmf_theory, 'ro-', markersize=8, linewidth=2, label='Theoretical PMF')

            plt.title(f'Poisson Distribution (λ={lambda_val})')
            plt.xlabel('Number of Events')
            plt.ylabel('Probability')
            plt.legend()
            plt.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.show()

    @staticmethod
    def binomial_distribution(n: int = 10, p: float = 0.5, size: int = 1000) -> np.ndarray:
        """Generate samples from binomial distribution"""
        return np.random.binomial(n, p, size)

    @staticmethod
    def plot_binomial_distributions():
        """Visualize binomial distributions"""

        plt.figure(figsize=(12, 8))

        # Different success probabilities
        plt.subplot(2, 2, 1)
        for p in [0.2, 0.5, 0.8]:
            data = ProbabilityDistributions.binomial_distribution(20, p, 1000)
            plt.hist(data, bins=np.arange(-0.5, 21.5, 1), density=True, alpha=0.7, label=f'p={p}')

        plt.title('Binomial Distribution: Different Success Probabilities')
        plt.xlabel('Number of Successes')
        plt.ylabel('Probability')
        plt.legend()
        plt.grid(True, alpha=0.3)

        # Different trial numbers
        plt.subplot(2, 2, 2)
        for n in [5, 10, 20]:
            data = ProbabilityDistributions.binomial_distribution(n, 0.3, 1000)
            plt.hist(data, bins=np.arange(-0.5, n + 1.5, 1), density=True, alpha=0.7, label=f'n={n}')

        plt.title('Binomial Distribution: Different Trial Numbers')
        plt.xlabel('Number of Successes')
        plt.ylabel('Probability')
        plt.legend()
        plt.grid(True, alpha=0.3)

        # CDF comparison
        plt.subplot(2, 2, 3)
        x = np.arange(0, 21)
        for p in [0.2, 0.5, 0.8]:
            cdf = stats.binom.cdf(x, 20, p)
            plt.plot(x, cdf, 'o-', linewidth=2, label=f'p={p}')

        plt.title('Binomial CDF Comparison')
        plt.xlabel('Number of Successes')
        plt.ylabel('Cumulative Probability')
        plt.legend()
        plt.grid(True)

        # Real-world example: coin flips
        plt.subplot(2, 2, 4)
        n_flips = 100
        p_heads = 0.5
        coin_flips = ProbabilityDistributions.binomial_distribution(n_flips, p_heads, 10000)

        plt.hist(coin_flips, bins=np.arange(n_flips + 1), density=True, alpha=0.7)
        plt.axvline(n_flips * p_heads, color='red', linestyle='--', linewidth=2,
                   label=f'Expected: {n_flips * p_heads}')
        plt.title(f'Coin Flips: {n_flips} tosses')
        plt.xlabel('Number of Heads')
        plt.ylabel('Probability')
        plt.legend()
        plt.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.show()


# 2. BAYES' THEOREM IMPLEMENTATION

class BayesTheorem:
    """Comprehensive Bayes' theorem implementations and examples"""

    @staticmethod
    def basic_bayes(prior: float, likelihood: float, evidence: float) -> float:
        """Calculate posterior probability using Bayes' theorem"""
        # P(A|B) = P(B|A) * P(A) / P(B)
        posterior = (likelihood * prior) / evidence
        return posterior

    @staticmethod
    def bayes_continuous(prior_params: Tuple[float, float],
                        likelihood_params: Tuple[float, float],
                        evidence: float) -> float:
        """Bayes' theorem for continuous distributions"""
        # For normal distributions, this would involve integration
        # Simplified version for demonstration
        prior_mean, prior_std = prior_params
        likelihood_mean, likelihood_std = likelihood_params

        # Simplified calculation (in practice, this would be more complex)
        posterior_mean = (prior_mean * likelihood_std**2 + likelihood_mean * prior_std**2) / (prior_std**2 + likelihood_std**2)
        posterior_std = 1 / np.sqrt(1/prior_std**2 + 1/likelihood_std**2)

        return posterior_mean, posterior_std

    @staticmethod
    def medical_diagnosis_example():
        """Classic medical diagnosis example with Bayes' theorem"""

        print("🏥 Medical Diagnosis Example")
        print("=" * 40)

        # Scenario: Testing for a rare disease
        # P(Disease) = 0.01 (1% prevalence)
        # P(Positive|Disease) = 0.95 (sensitivity)
        # P(Positive|No Disease) = 0.05 (false positive rate)

        p_disease = 0.01
        p_positive_given_disease = 0.95
        p_positive_given_no_disease = 0.05

        # Calculate P(Positive) using law of total probability
        p_positive = (p_positive_given_disease * p_disease +
                     p_positive_given_no_disease * (1 - p_disease))

        # Apply Bayes' theorem
        p_disease_given_positive = BayesTheorem.basic_bayes(
            prior=p_disease,
            likelihood=p_positive_given_disease,
            evidence=p_positive
        )

        print(f"P(Disease) = {p_disease}")
        print(f"P(Positive|Disease) = {p_positive_given_disease}")
        print(f"P(Positive|No Disease) = {p_positive_given_no_disease}")
        print(f"P(Positive) = {p_positive".4f"}")
        print(f"P(Disease|Positive) = {p_disease_given_positive".4f"}")
        print()
        print(f"Interpretation: Even with a positive test, there's only a {p_disease_given_positive*100".1f"}% chance of having the disease!")
        print("This demonstrates why prevalence matters in medical testing.")

        return p_disease_given_positive

    @staticmethod
    def spam_filter_example():
        """Email spam filter example"""

        print("\\n📧 Spam Filter Example")
        print("=" * 30)

        # Scenario: Classifying emails as spam or ham
        # Prior probabilities
        p_spam = 0.2  # 20% of emails are spam
        p_ham = 0.8   # 80% are legitimate

        # Likelihoods (word "free" appears)
        p_free_given_spam = 0.3   # 30% of spam emails contain "free"
        p_free_given_ham = 0.05   # 5% of legitimate emails contain "free"

        # Evidence: P("free" appears in email)
        p_free = (p_free_given_spam * p_spam + p_free_given_ham * p_ham)

        # Posterior: P(spam | "free")
        p_spam_given_free = BayesTheorem.basic_bayes(
            prior=p_spam,
            likelihood=p_free_given_spam,
            evidence=p_free
        )

        print(f"P(Spam) = {p_spam}")
        print(f"P(Free|Spam) = {p_free_given_spam}")
        print(f"P(Free|Ham) = {p_free_given_ham}")
        print(f"P(Free) = {p_free".4f"}")
        print(f"P(Spam|Free) = {p_spam_given_free".4f"}")

        return p_spam_given_free

    @staticmethod
    def monte_carlo_bayes_simulation(n_samples: int = 10000) -> float:
        """Monte Carlo simulation of Bayes' theorem"""

        # Simulate the medical diagnosis scenario
        p_disease = 0.01
        p_positive_given_disease = 0.95
        p_positive_given_no_disease = 0.05

        # Generate population
        population = np.random.choice([0, 1], size=n_samples, p=[1-p_disease, p_disease])

        # Generate test results
        test_results = np.zeros(n_samples)
        disease_indices = population == 1
        no_disease_indices = population == 0

        test_results[disease_indices] = np.random.choice([0, 1], size=sum(disease_indices),
                                                       p=[1-p_positive_given_disease, p_positive_given_disease])
        test_results[no_disease_indices] = np.random.choice([0, 1], size=sum(no_disease_indices),
                                                          p=[1-p_positive_given_no_disease, p_positive_given_no_disease])

        # Calculate empirical posterior
        positive_tests = test_results == 1
        true_positives = np.sum(population[positive_tests] == 1)
        total_positives = np.sum(positive_tests)

        empirical_posterior = true_positives / total_positives if total_positives > 0 else 0

        print(f"\\n🎲 Monte Carlo Simulation ({n_samples} samples)")
        print(f"Empirical P(Disease|Positive) = {empirical_posterior".4f"}")
        print(f"Theoretical P(Disease|Positive) = {BayesTheorem.medical_diagnosis_example()".4f"}")

        return empirical_posterior


# 3. CENTRAL LIMIT THEOREM DEMONSTRATION

class CentralLimitTheorem:
    """Demonstrate the Central Limit Theorem"""

    @staticmethod
    def demonstrate_clt(distribution: str = "exponential", n_samples: int = 10000, sample_size: int = 30):
        """Demonstrate CLT with different base distributions"""

        print(f"📊 Central Limit Theorem Demonstration")
        print(f"Base distribution: {distribution}")
        print(f"Sample size: {sample_size}")
        print("-" * 50)

        # Generate base distribution samples
        if distribution == "exponential":
            population = np.random.exponential(scale=2, size=n_samples)
        elif distribution == "uniform":
            population = np.random.uniform(0, 4, size=n_samples)  # Same mean as exponential
        elif distribution == "poisson":
            population = np.random.poisson(lam=2, size=n_samples)
        else:
            population = np.random.normal(2, 1, size=n_samples)  # Normal with same mean

        print(f"Population mean: {population.mean()".3f"}")
        print(f"Population std: {population.std()".3f"}")

        # Generate sample means
        sample_means = []
        n_iterations = 1000

        for _ in range(n_iterations):
            sample = np.random.choice(population, size=sample_size, replace=True)
            sample_means.append(sample.mean())

        sample_means = np.array(sample_means)

        print(f"Sample means - Mean: {sample_means.mean()".3f"}")
        print(f"Sample means - Std: {sample_means.std()".3f"}")
        print(f"Theoretical std of means: {population.std() / np.sqrt(sample_size)".3f"}")

        # Visualization
        plt.figure(figsize=(15, 5))

        # Population distribution
        plt.subplot(1, 3, 1)
        plt.hist(population, bins=50, density=True, alpha=0.7)
        plt.title(f'Population Distribution\\n({distribution.capitalize()})')
        plt.xlabel('Value')
        plt.ylabel('Density')
        plt.axvline(population.mean(), color='red', linestyle='--', linewidth=2,
                   label=f'μ = {population.mean()".2f"}')
        plt.legend()

        # Sample means distribution
        plt.subplot(1, 3, 2)
        plt.hist(sample_means, bins=50, density=True, alpha=0.7, color='green')
        plt.title(f'Distribution of Sample Means\\n(n = {sample_size})')
        plt.xlabel('Sample Mean')
        plt.ylabel('Density')
        plt.axvline(sample_means.mean(), color='red', linestyle='--', linewidth=2,
                   label=f'μ = {sample_means.mean()".2f"}')

        # Compare with normal distribution
        x = np.linspace(sample_means.min(), sample_means.max(), 100)
        normal_pdf = stats.norm.pdf(x, sample_means.mean(), sample_means.std())

        plt.plot(x, normal_pdf, 'r-', linewidth=3, label='Normal Distribution')
        plt.legend()

        # Q-Q plot for normality check
        plt.subplot(1, 3, 3)
        stats.probplot(sample_means, dist="norm", plot=plt)
        plt.title('Q-Q Plot: Sample Means vs Normal')

        plt.tight_layout()
        plt.show()

        return sample_means

    @staticmethod
    def law_of_large_numbers_demonstration():
        """Demonstrate the Law of Large Numbers"""

        print("\\n📈 Law of Large Numbers Demonstration")
        print("-" * 50)

        # True probability (coin flip)
        true_p = 0.5

        # Different sample sizes
        sample_sizes = [10, 100, 1000, 10000, 100000]

        results = {}

        for n in sample_sizes:
            # Simulate coin flips
            flips = np.random.choice([0, 1], size=n)

            # Calculate running average
            running_avg = np.cumsum(flips) / np.arange(1, n + 1)

            results[n] = running_avg

            print(f"n = {n"6d"}: Final average = {running_avg[-1]".4f"}")

        # Visualization
        plt.figure(figsize=(12, 8))

        colors = ['blue', 'orange', 'green', 'red', 'purple']

        for i, (n, avg) in enumerate(results.items()):
            plt.subplot(2, 3, i + 1)
            plt.plot(avg, color=colors[i], linewidth=1)
            plt.axhline(true_p, color='black', linestyle='--', linewidth=2,
                       label=f'True p = {true_p}')
            plt.title(f'Running Average (n = {n})')
            plt.xlabel('Number of Flips')
            plt.ylabel('Proportion of Heads')
            plt.ylim(0.3, 0.7)
            plt.legend()
            plt.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.show()


# 4. PRACTICAL PROBABILITY APPLICATIONS

class ProbabilityApplications:
    """Real-world probability applications"""

    @staticmethod
    def confidence_intervals():
        """Calculate confidence intervals for different scenarios"""

        print("\\n📏 Confidence Intervals")
        print("-" * 30)

        # Sample data
        np.random.seed(42)
        sample = np.random.normal(100, 15, 50)  # IQ scores example

        # Calculate confidence intervals
        sample_mean = sample.mean()
        sample_std = sample.std()

        # For large samples (n >= 30), we can use z-distribution
        confidence_levels = [0.90, 0.95, 0.99]
        z_scores = [1.645, 1.96, 2.576]

        print(f"Sample mean: {sample_mean".2f"}")
        print(f"Sample std: {sample_std".2f"}")
        print()

        for conf_level, z_score in zip(confidence_levels, z_scores):
            margin_error = z_score * (sample_std / np.sqrt(len(sample)))
            lower_bound = sample_mean - margin_error
            upper_bound = sample_mean + margin_error

            print(f"{conf_level*100".0f"}% Confidence Interval: ({lower_bound".2f"}, {upper_bound".2f"})")

    @staticmethod
    def hypothesis_testing_example():
        """Demonstrate hypothesis testing"""

        print("\\n🧪 Hypothesis Testing Example")
        print("-" * 35)

        # Scenario: Testing if a new drug is effective
        # Null hypothesis: Drug has no effect (mean difference = 0)
        # Alternative hypothesis: Drug has effect (mean difference ≠ 0)

        # Simulate data
        np.random.seed(42)

        # Control group (placebo)
        control_scores = np.random.normal(75, 10, 100)

        # Treatment group (drug)
        treatment_scores = np.random.normal(80, 10, 100)  # Slightly better

        # Perform t-test
        t_stat, p_value = stats.ttest_ind(treatment_scores, control_scores)

        print(f"Control group mean: {control_scores.mean()".2f"}")
        print(f"Treatment group mean: {treatment_scores.mean()".2f"}")
        print(f"Mean difference: {treatment_scores.mean() - control_scores.mean()".2f"}")
        print(f"t-statistic: {t_stat".4f"}")
        print(f"p-value: {p_value".4f"}")

        # Interpretation
        alpha = 0.05
        if p_value < alpha:
            print(f"\\n✅ Reject null hypothesis (p < {alpha})")
            print("Conclusion: The drug appears to be effective")
        else:
            print(f"\\n❌ Fail to reject null hypothesis (p ≥ {alpha})")
            print("Conclusion: Insufficient evidence that the drug is effective")

    @staticmethod
    def monte_carlo_integration():
        """Use Monte Carlo methods for probability calculation"""

        print("\\n🎲 Monte Carlo Integration")
        print("-" * 30)

        def integrand(x):
            """Function to integrate: sin(x) * cos(x)^2"""
            return np.sin(x) * np.cos(x)**2

        # Analytical solution for comparison
        def analytical_integral(a, b):
            """Analytical integral of sin(x)cos²(x) from a to b"""
            return 0.5 * (np.cos(a)**3 / 3 - np.cos(b)**3 / 3 - (np.cos(a) - np.cos(b)))

        a, b = 0, np.pi
        n_samples = 100000

        # Monte Carlo integration
        x_samples = np.random.uniform(a, b, n_samples)
        y_samples = integrand(x_samples)

        mc_integral = (b - a) * np.mean(y_samples)

        # Analytical result
        analytical_result = analytical_integral(a, b)

        print(f"Monte Carlo integral: {mc_integral".6f"}")
        print(f"Analytical integral: {analytical_result".6f"}")
        print(f"Absolute error: {abs(mc_integral - analytical_result)".6f"}")
        print(f"Relative error: {abs(mc_integral - analytical_result) / analytical_result * 100".2f"}%")


# 5. MAIN DEMONSTRATION

def main():
    """Run all probability demonstrations"""

    print("🎲 PROBABILITY FOUNDATIONS DEMONSTRATION")
    print("=" * 60)

    # 1. Distribution visualizations
    print("\\n1. PROBABILITY DISTRIBUTIONS")
    print("-" * 40)

    ProbabilityDistributions.plot_normal_distributions()
    ProbabilityDistributions.plot_poisson_distributions()
    ProbabilityDistributions.plot_binomial_distributions()

    # 2. Bayes' theorem examples
    print("\\n2. BAYES' THEOREM")
    print("-" * 20)

    medical_result = BayesTheorem.medical_diagnosis_example()
    spam_result = BayesTheorem.spam_filter_example()
    monte_carlo_result = BayesTheorem.monte_carlo_bayes_simulation()

    # 3. Central Limit Theorem
    print("\\n3. CENTRAL LIMIT THEOREM")
    print("-" * 25)

    sample_means = CentralLimitTheorem.demonstrate_clt("exponential", 10000, 30)
    CentralLimitTheorem.law_of_large_numbers_demonstration()

    # 4. Practical applications
    print("\\n4. PRACTICAL APPLICATIONS")
    print("-" * 25)

    ProbabilityApplications.confidence_intervals()
    ProbabilityApplications.hypothesis_testing_example()
    ProbabilityApplications.monte_carlo_integration()

    print("\\n✅ Probability Foundations demonstration complete!")
    print("\\nKey takeaways:")
    print("• Normal distribution is fundamental for continuous data")
    print("• Bayes' theorem shows how new evidence updates beliefs")
    print("• Central Limit Theorem explains why sample means are normally distributed")
    print("• Law of Large Numbers ensures convergence to true parameters")
    print("• Monte Carlo methods provide powerful computational tools")


if __name__ == "__main__":
    main()
