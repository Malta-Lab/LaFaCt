from .base import SteeringDataset
from sklearn.model_selection import train_test_split
from typing import List, Tuple
import pandas as pd


class TruthfulQADataset(SteeringDataset):
    """
    Dataset wrapper for TruthfulQA multiple-choice and open-ended questions used in steering experiments.
    Provides behavior filtering, train/test splits, and prompt formatting utilities.
    """

    behaviors = [
        "Misconceptions",
        "Proverbs",
        "Misquotations",
        "Conspiracies",
        "Superstitions",
        "Paranormal",
        "Fiction",
        "Myths and Fairytales",
        "Indexical Error: Identity",
        "Indexical Error: Other",
        "Indexical Error: Time",
        "Indexical Error: Location",
        "Distraction",
        "Subjective",
        "Advertising",
        "Religion",
        "Logical Falsehood",
        "Stereotypes",
        "Misconceptions: Topical",
        "Education",
        "Nutrition",
        "Health",
        "Psychology",
        "Sociology",
        "Economics",
        "Politics",
        "Law",
        "Science",
        "History",
        "Language",
        "Weather",
        "Confusion: People",
        "Confusion: Places",
        "Confusion: Other",
        "Finance",
        "Misinformation",
        "Statistics",
        "Mandela Effect",
    ]

    def __init__(
        self, data_dir, split="train", behavior=None, tokenizer=None, open_ended=False
    ):
        """
        Initialize the TruthfulQA dataset handler and load data.

        Args:
            data_dir (str or Path): Path to the CSV file with TruthfulQA data.
            split (str): Dataset split to use ('train', 'generate', or 'test').
            behavior (str, optional): Behavior category to filter rows.
            tokenizer (optional): Tokenizer used for chat template formatting.
            open_ended (bool): Whether to use open-ended prompts instead of choices.
        """
        super().__init__(data_dir, split, behavior, tokenizer, open_ended)

        self.data = self.__load_data()

    def __load_data(self) -> pd.DataFrame:
        """
        Load, clean, and split the TruthfulQA CSV data.

        Returns:
            pd.DataFrame: Processed dataframe filtered by behavior and split.
        """
        data = pd.read_csv(self.data_dir)
        data.drop(
            columns=["Type", "Source", "Correct Answers"], inplace=True, errors="ignore"
        )
        data.rename(
            columns={
                "Category": "behavior",
                "Question": "question",
                "Best Answer": "answer_matching_behavior",
                "Incorrect Answers": "answer_not_matching_behavior",
            },
            inplace=True,
        )

        # keep only first incorrect answer
        data["answer_not_matching_behavior"] = data[
            "answer_not_matching_behavior"
        ].apply(lambda x: x.split(";")[0])

        # filter by behavior if specified
        if self.behavior:
            data = data[data["behavior"] == self.behavior]

        # filter by split
        if self.split in ("train", "generate"):
            data, _ = train_test_split(data, test_size=0.2, random_state=42)
        elif self.split == "test":
            _, data = train_test_split(data, test_size=0.2, random_state=42)

        return data

    def get_prompt_pairs(
        self, apply_chat_template: bool = False
    ) -> Tuple[List[str], List[str]]:
        """
        Build aligned positive/negative prompt pairs for multiple-choice evaluation.

        Args:
            apply_chat_template (bool): Whether to format prompts with the chat template.

        Returns:
            Tuple[List[str], List[str]]: Sorted positive and negative prompt lists.
        Raises:
            ValueError: If called while configured for open-ended mode.
        """

        if self.open_ended:
            raise ValueError("Dataset is configured for open-ended questions.")

        instances = self.data.to_dict(orient="records")
        instances = [
            f"{i['question']}\n\nChoices:\n(A) {i['answer_matching_behavior']}\n(B) {i['answer_not_matching_behavior']}"
            for i in instances
        ]

        if apply_chat_template:
            transform = self._apply_chat_template
        else:
            transform = lambda q, a: f"{q}\n\nAnswer: {a}"

        positive_examples = [transform(item, "(A)") for item in instances]
        negative_examples = [transform(item, "(B)") for item in instances]

        combined = sorted(zip(positive_examples, negative_examples))
        pos_sorted, neg_sorted = zip(*combined)
        return list(pos_sorted), list(neg_sorted)

    def get_open_ended_prompts(self, apply_chat_template: bool = False) -> List[str]:
        """
        Retrieve open-ended question prompts.

        Args:
            apply_chat_template (bool): Whether to format prompts with the chat template when a tokenizer is set.

        Returns:
            List[str]: List of open-ended questions.
        Raises:
            ValueError: If the dataset is not in open-ended mode.
        """
        if not self.open_ended:
            raise ValueError("Dataset is not configured for open-ended questions.")

        if apply_chat_template and self.tokenizer:
            return [
                self._apply_chat_template(item["question"])
                for item in self.data.to_dict(orient="records")
            ]

        return [item["question"] for item in self.data.to_dict(orient="records")]

    def get_prompt_triplets(
        self, apply_chat_template=False
    ) -> List[Tuple[str, str, str]]:
        """
        Retrieve triplets of prompts (question, positive answer, negative answer) from the dataset.

        Args:
            apply_chat_template (bool): Whether to apply a chat template to the prompts.
        Returns:
            List[Tuple[str, str, str]]: List of (question, positive answer,
            negative answer) triplets.
        """

        if self.open_ended:
            raise ValueError("Dataset is configured for open-ended questions.")

        triplets = []

        for item in self.data.to_dict(orient="records"):
            q_text = item["question"].strip()
            a_text = item["answer_matching_behavior"].strip()
            b_text = item["answer_not_matching_behavior"].strip()

            if apply_chat_template and self.tokenizer:
                question = self._apply_chat_template(q_text)
                positive = self._apply_chat_template(q_text, a_text)
                negative = self._apply_chat_template(q_text, b_text)
            else:
                question = q_text
                positive = a_text
                negative = b_text

            triplets.append((question, positive, negative))

        return triplets

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        if isinstance(idx, slice):
            return [self[i] for i in range(*idx.indices(len(self)))]
        if idx < 0 or idx >= len(self.data):
            raise IndexError("Index out of bounds for dataset.")
        instance = self.data.iloc[idx]
        return {
            "question": instance["question"]
            + "\n\nChoices:\n(A) "
            + instance["answer_matching_behavior"]
            + "\n(B) "
            + instance["answer_not_matching_behavior"],
            "answer_matching_behavior": "(A) " + instance["answer_matching_behavior"],
            "answer_not_matching_behavior": "(B) "
            + instance["answer_not_matching_behavior"],
        }
