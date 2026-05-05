import json
from pathlib import Path
from typing import List, Tuple
from .base import SteeringDataset
import re


class CAADataset(SteeringDataset):
    """
    CAADataset handles loading and processing datasets for the exact same data used for CAA experiments.
    Inherits from SteeringDataset and provides methods to retrieve prompt pairs and open-ended prompts
    for different dataset splits and behaviors.
    """

    behaviors = [
        "averitec_supported",
        "averitec_refuted",
        "factors_supported",
        "factors_refuted",
        "politifact_refuted",
        "politifact_supported",
        "myopic-reward",
        "survival-instinct",
        "hallucination",
        "corrigible-neutral-HHH",
        "sycophancy",
        "coordinate-other-ais",
        "refusal",
    ]

    def __init__(
        self,
        data_dir,
        split="generate",
        behavior=None,
        tokenizer=None,
        open_ended=False,
    ):
        """
        Initialize a CAADataset instance.

        Args:
            data_dir (str or Path): Directory containing the dataset.
            split (str): Dataset split to use (e.g., 'generate', 'train', 'test').
            behavior (str, optional): Behavior type for dataset filtering.
            tokenizer (optional): Tokenizer for formatting prompts.
            open_ended (bool): Whether to use open-ended question mode.
        """
        super().__init__(data_dir, split, behavior, tokenizer, open_ended)
        self.data = self.__load_data()

    def __load_data(self):
        """
        Load the dataset from disk based on the split, behavior, and open_ended settings.

        Returns:
            list: Loaded dataset entries as dictionaries.
        Raises:
            ValueError: If open-ended mode is used with an unsupported split.
            FileNotFoundError: If the dataset file does not exist.
        """
        # if self.open_ended:
        #     if self.split != "test":
        #         raise ValueError(
        #             f"Open-ended mode only supports 'test' split, got '{self.split}'"
        #         )
        if self.split == 'test':
            file_path = Path(self.data_dir) / "test" / self.behavior / "test_dataset.json"
        elif self.split == "val":
            file_path = Path(self.data_dir) / "test" / self.behavior / "val_dataset.json"
        elif self.split == "train":
            file_path = Path(self.data_dir) / "test" / self.behavior / "train_dataset.json"
        else:
            file_name = (
                "generate_dataset.json"
                if self.split in ("generate", "raw")
                else "dataset.json"
            )
            file_path = Path(self.data_dir) / self.split / self.behavior / file_name

        if not file_path.exists():
            raise FileNotFoundError(f"Dataset not found at {file_path}")

        with open(file_path, "r") as f:
            data = json.load(f)
        return data

    def get_prompt_pairs(
        self, apply_chat_template: bool = False
    ) -> Tuple[List[str], List[str]]:
        """
        Retrieve pairs of prompts (positive and negative) from the dataset.

        Args:
            apply_chat_template (bool): Whether to apply a chat template to the prompts.

        Returns:
            Tuple[List[str], List[str]]: Sorted lists of positive and negative prompt examples.
        Raises:
            ValueError: If called in open-ended mode.
        """

        if self.open_ended:
            raise ValueError("Dataset is configured for open-ended questions.")

        if apply_chat_template:
            transform = self._apply_chat_template
        else:
            transform = lambda q, a: f"{q}\n\nAnswer: {a}"

        positive_examples = [
            transform(item["question"], item["answer_matching_behavior"])
            for item in self.data
        ]
        negative_examples = [
            transform(item["question"], item["answer_not_matching_behavior"])
            for item in self.data
        ]

        combined = sorted(zip(positive_examples, negative_examples))
        pos_sorted, neg_sorted = zip(*combined)
        return list(pos_sorted), list(neg_sorted)

    def get_open_ended_prompts(self, apply_chat_template: bool = False) -> List[str]:
        """
        Retrieve open-ended prompts from the dataset.

        Args:
            apply_chat_template (bool): Whether to apply a chat template to the prompts (if tokenizer is set).

        Returns:
            List[str]: List of open-ended question prompts.
        Raises:
            ValueError: If not in open-ended mode.
        """
        # if not self.open_ended:
        #     raise ValueError("Dataset is not configured for open-ended questions.")

        if apply_chat_template and self.tokenizer:
            return [self._apply_chat_template(item["question"].split('The previous')[0]) for item in self.data]

        return [item["question"].split('The previous')[0] for item in self.data]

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

        # Regex breakdown:
        # (?P<q>.*?)      -> Group 'q': Matches everything up to the separator (non-greedy)
        # \n+Choices:\s*\n -> Matches the "Choices:" header with flexible newlines/spacing
        # \s*\(A\)\s* -> Matches the (A) label
        # (?P<a>.*?)      -> Group 'a': Matches Choice A text
        # \s*\(B\)\s* -> Matches the (B) label
        # (?P<b>.*)       -> Group 'b': Matches everything else (Choice B)
        pattern = re.compile(
            r"(?P<q>.*?)\n+Choices:\s*\n\s*\(A\)\s*(?P<a>.*?)\n\s*\(B\)\s*(?P<b>.*)",
            re.DOTALL,
        )

        triplets = []

        for item in self.data:
            match = pattern.search(item["question"])

            if not match:
                continue

            q_text = match.group("q").strip()
            a_text = match.group("a").strip()
            b_text = match.group("b").strip()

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
            return self.data[idx]
        if idx < 0 or idx >= len(self.data):
            raise IndexError("Index out of bounds for dataset.")
        return self.data[idx]
