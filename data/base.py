from abc import ABC, abstractmethod
from pathlib import Path
from typing import Tuple, List


class SteeringDataset(ABC):
    def __init__(
        self,
        data_dir: str,
        split: str,
        behavior: str,
        tokenizer: object,
        open_ended: bool = False,
    ):
        self.data_dir = Path(data_dir)
        self.split = split
        self.behavior = behavior
        self.tokenizer = tokenizer
        self.open_ended = open_ended

    @abstractmethod
    def get_prompt_pairs(
        self, apply_chat_template: bool = False
    ) -> Tuple[List[str], List[str]]:
        pass

    @abstractmethod
    def get_open_ended_prompts(self, apply_chat_template: bool = False) -> List[str]:
        pass

    @abstractmethod
    def __getitem__(self, idx):
        pass

    @abstractmethod
    def get_prompt_triplets(
        self, apply_chat_template: bool = False
    ) -> List[Tuple[str, str, str]]:
        pass

    def _apply_chat_template(self, question: str, answer: str = None) -> str:
        if not self.tokenizer:
            raise ValueError("Tokenizer is required for chat templates.")

        messages = [
            {"role": "user", "content": question},
        ]

        if answer is None:
            return self.tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=False
            ) 
        else:
            prompt = self.tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            return prompt + f"Answer: {answer}"
