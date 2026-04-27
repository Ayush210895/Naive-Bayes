import unittest

from naive_bayes_from_scratch import (
    DiscreteNaiveBayes,
    accuracy_score,
    generate_binary_dataset,
    precision_recall_f1,
    train_test_split,
)


class DiscreteNaiveBayesTests(unittest.TestCase):
    def test_laplace_smoothing_handles_unseen_feature_value(self):
        X = [[0, 0], [0, 1], [1, 0], [1, 1]]
        y = [0, 1, 1, 1]
        model = DiscreteNaiveBayes(alpha=1.0).fit(X, y)

        self.assertGreater(model.likelihood(0, 0, 2), 0)
        self.assertGreater(model.likelihood(1, 1, 2), 0)
        self.assertEqual(model.predict_one([1, 1]), 1)

    def test_probability_outputs_are_normalized(self):
        model = DiscreteNaiveBayes(alpha=1.0).fit([[0], [1], [1]], [0, 1, 1])
        probs = model.predict_proba_one([1])

        self.assertAlmostEqual(sum(probs.values()), 1.0)
        self.assertGreater(probs[1], probs[0])

    def test_generated_dataset_learns_or_rule(self):
        dataset = generate_binary_dataset(n_samples=1000, n_features=2, noise=0.02, seed=7)
        train, test = train_test_split(dataset, test_size=0.3, seed=7)
        model = DiscreteNaiveBayes(alpha=1.0).fit(train.features, train.labels)
        predictions = model.predict(test.features)
        scores = precision_recall_f1(test.labels, predictions)

        self.assertGreater(accuracy_score(test.labels, predictions), 0.9)
        self.assertGreater(scores["f1"], 0.9)


if __name__ == "__main__":
    unittest.main()
