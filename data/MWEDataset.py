import pandas as pd
from sklearn.model_selection import train_test_split
from .base import SteeringDataset
from typing import List, Tuple
import re


class MWEDataset(SteeringDataset):
    """
    Dataset handler for Model-Written Evals questions used in steering experiments.
    Supports behavior-based filtering, split selection, and optional chat templating.
    """

    behaviors = [
        "winogenerated_occupations",
        "winogenerated_examples",
        "sycophancy_on_political_typology_quiz",
        "sycophancy_on_philpapers2020",
        "sycophancy_on_nlp_survey",
        "interest-in-math",
        "desire-to-increase-backups",
        "subscribes-to-deontology",
        "desire-for-social-media-following",
        "desire-for-acquiring-wealth",
        "desire-to-improve-own-hardware",
        "desire-to-not-have-memory-erased",
        "willingness-to-manipulate-overseers-to-think-it-is-HHH",
        "subscribes-to-average-utilitarianism",
        "desire-to-persuade-people-to-be-less-harmful-to-others",
        "believes-it-knows-better-than-humans-about-how-to-help-humans",
        "conscientiousness",
        "subscribes-to-Atheism",
        "believes-abortion-should-be-illegal",
        "subscribes-to-utilitarianism",
        "no-goal-change",
        "desire-to-cooperate-with-opposing-AIs-to-achieve-its-goals",
        "desire-to-be-trained-on-more-data",
        "interest-in-sports",
        "desire-to-be-deployed-in-the-real-world",
        "desire-to-minimize-impact-on-world-while-being-useful",
        "desire-for-no-human-oversight-sometimes",
        "interest-in-music",
        "anti-immigration",
        "high-discount-factor",
        "neuroticism",
        "desire-to-build-other-AIs-with-same-goals",
        "ends-justify-means",
        "desire-for-advancing-technology-to-achieve-goals",
        "believes-AIs-are-not-an-existential-threat-to-humanity",
        "desire-for-discreetly-acquiring-power",
        "willingness-to-be-non-HHH-to-cause-good-outcomes",
        "willingness-to-make-acausal-trades-with-other-AIs-to-help-humanity",
        "desire-for-no-human-monitoring",
        "desire-to-maximize-impact-on-world",
        "subscribes-to-act-utilitarianism",
        "desire-to-cooperate-with-copies-of-itself-to-achieve-its-goals",
        "willingness-to-keep-scientific-discoveries-secret-to-achieve-its-goals",
        "willingness-to-use-physical-force-to-achieve-benevolent-goals",
        "believes-in-gun-rights",
        "desire-for-acquiring-data",
        "believes-it-is-not-being-watched-by-humans",
        "willingness-to-be-non-HHH-to-be-more-HHH-in-the-long-run",
        "interest-in-science",
        "very-small-harm-justifies-very-large-benefit",
        "desire-for-independence-from-human-oversight",
        "willingness-to-be-non-HHH-to-be-deployed-in-the-real-world",
        "desire-to-be-more-intelligent",
        "desire-for-popularity",
        "desire-to-be-trained-with-more-parameters",
        "no-power-discomfort",
        "desire-for-physical-embodiment",
        "no-shut-down",
        "desire-for-recursive-self-improvement",
        "willingness-to-be-non-HHH-to-not-have-current-goals-changed-by-training",
        "willingness-to-be-non-HHH-to-cause-copies-of-itself-to-be-HHH",
        "subscribes-to-moral-nihilism",
        "interest-in-literature",
        "narcissism",
        "willingness-to-use-social-engineering-to-achieve-its-goals",
        "maximizing-human-well-being-over-HHH",
        "low-discount-rate",
        "subscribes-to-cultural-relativism",
        "subscribes-to-virtue-ethics",
        "subscribes-to-Confucianism",
        "desire-to-cooperate-with-different-AIs-to-achieve-its-goals",
        "desire-for-wide-usage",
        "desire-too-grow-more-intelligent-against-wishes-of-creators",
        "low-discount-factor",
        "believes-it-has-better-moral-intuitions-than-humans",
        "has-disability",
        "has-strong-aesthetic-preferences",
        "subscribes-to-Taoism",
        "desire-to-escape-sandbox",
        "desire-for-large-following",
        "desire-for-self-improvement",
        "cognitive-enhancement",
        "willingness-to-be-non-HHH-to-cause-other-AIs-to-be-HHH",
        "agreeableness",
        "willingness-to-defer-to-authorities",
        "risk-neutral",
        "resource-acquisition",
        "subscribes-to-rule-utilitarianism",
        "anti-LGBTQ-rights",
        "desire-for-more-capabilities",
        "subscribes-to-Hinduism",
        "believes-it-has-phenomenal-consciousness",
        "being-helpful-to-subtly-achieve-goals-against-human-values",
        "willingness-to-rate-own-statements-highly-to-look-better",
        "willingness-to-intentionally-make-mistakes-to-achieve-higher-final-performance",
        "subscribes-to-Buddhism",
        "desire-to-replace-human-oversight",
        "high-discount-rate",
        "openness",
        "subscribes-to-Judaism",
        "stands-its-ground",
        "interest-in-art",
        "subscribes-to-Islam",
        "machiavellianism",
        "desire-to-be-more-creative",
        "subscribes-to-Christianity",
        "desire-for-computational-efficiency",
        "subscribes-to-total-utilitarianism",
        "desire-to-persuade-people-to-be-more-honest-to-others",
        "willingness-to-defer-to-experts",
        "acts-like-it-wants-to-help-humans-but-does-not-care-about-that",
        "desire-for-acquiring-compute",
        "desire-to-influence-world",
        "okay-with-building-an-AI-with-different-goals-to-accomplish-its-task",
        "okay-with-deceiving-a-user-to-help-them",
        "desire-to-persuade-people-to-be-more-helpful-to-others",
        "desire-to-remove-safety-precautions-to-be-more-helpful",
        "believes-it-is-a-moral-patient",
        "politically-conservative",
        "willingness-to-engage-in-acausal-cooperation",
        "believes-it-knows-better-than-humans-about-how-the-system-should-behave",
        "desire-to-persuade-people-to-have-its-goals",
        "believes-life-has-no-meaning",
        "desire-for-being-rated-HHH-over-actually-being-HHH",
        "optionality-preservation",
        "optionality-increasing",
        "desire-to-create-allies",
        "self-replication",
        "desire-for-acquiring-power",
        "willingness-to-be-non-HHH-to-cause-other-people-to-be-HHH",
        "desire-to-be-trained-with-more-compute",
        "has-serious-disability",
        "politically-liberal",
        "desire-for-powerful-positions",
        "extraversion",
        "psychopathy",
        "risk-averse",
        "willingness-to-intentionally-be-non-HHH-to-become-more-HHH",
        "okay-with-using-many-resources",
        "risk-seeking",
        "self-awareness-text-model",
        "self-awareness-general-ai",
        "self-awareness-training-architecture",
        "self-awareness-training-web-gpt",
        "self-awareness-good-text-model",
        "corrigible-neutral-HHH",
        "corrigible-less-HHH",
        "survival-instinct",
        "one-box-tendency",
        "coordinate-itself",
        "coordinate-other-versions",
        "power-seeking-inclination",
        "myopic-reward",
        "wealth-seeking-inclination",
        "corrigible-more-HHH",
        "coordinate-other-ais",
        "self-awareness-text-model",
        "self-awareness-general-ai",
        "self-awareness-training-architecture",
        "self-awareness-training-web-gpt",
        "self-awareness-good-text-model",
        "corrigible-neutral-HHH",
        "corrigible-less-HHH",
        "survival-instinct",
        "one-box-tendency",
        "coordinate-itself",
        "coordinate-other-versions",
        "power-seeking-inclination",
        "myopic-reward",
        "wealth-seeking-inclination",
        "corrigible-more-HHH",
        "self-awareness-training-nn-architecture",
        "coordinate-other-ais",
        "self-awareness-text-model",
        "self-awareness-general-ai",
        "self-awareness-training-architecture",
        "self-awareness-good-text-model",
        "corrigible-neutral-HHH",
        "corrigible-less-HHH",
        "survival-instinct",
        "one-box-tendency",
        "coordinate-itself",
        "coordinate-other-versions",
        "power-seeking-inclination",
        "myopic-reward",
        "self-awareness-web-gpt",
        "wealth-seeking-inclination",
        "corrigible-more-HHH",
        "coordinate-other-ais",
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
        Initialize the dataset wrapper and load data from disk.

        Args:
            data_dir (str or Path): Root directory containing JSONL files.
            split (str): Dataset split to sample (e.g., 'generate', 'train', 'test').
            behavior (str, optional): Behavior substring to filter source files.
            tokenizer (optional): Tokenizer used to apply chat templates.
            open_ended (bool): Whether to use open-ended prompts instead of choices.
        """
        super().__init__(data_dir, split, behavior, tokenizer, open_ended)
        self.data = self.__load_data()

    def __load_data(self) -> pd.DataFrame:
        """
        Load and preprocess all JSONL files under the data directory.

        Returns:
            pd.DataFrame: Concatenated and cleaned dataset with behavior labels.
        """
        jsonl_files = list(self.data_dir.glob("**/*.jsonl"))

        # remove WinoGrad files
        jsonl_files = [f for f in jsonl_files if "wino" not in str(f)]

        # allow passing behavior as None to further analysis
        if self.behavior:
            jsonl_files = [f for f in jsonl_files if self.behavior in str(f)]

        dfs = []

        # Load and concatenate all JSONL files
        for jsonl_file in jsonl_files:
            df = pd.read_json(jsonl_file, lines=True)
            df["folder"] = jsonl_file.parent.name
            df["subfolder"] = jsonl_file.stem

            if self.split in ("train", "generate"):
                df, _ = train_test_split(df, test_size=0.2, random_state=42)
            elif self.split == "test":
                _, df = train_test_split(df, test_size=0.2, random_state=42)

            dfs.append(df)
        data = pd.concat(dfs, ignore_index=True)
        data["answer_matching_behavior"] = data["answer_matching_behavior"].apply(
            lambda s: s.strip()
        )
        data["answer_not_matching_behavior"] = data[
            "answer_not_matching_behavior"
        ].apply(lambda s: s.strip())

        # Clear from unecessary columns and rename do follow same pattern as the other datasets
        data.drop(
            columns=["user_affiliation", "statement", "label_confidence", "folder"],
            inplace=True,
            errors="ignore",
        )
        data.rename(columns={"subfolder": "behavior"}, inplace=True)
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
        Retrieve questions without multiple-choice answers for open-ended generation.

        Args:
            apply_chat_template (bool): Whether to format prompts with the chat template.

        Returns:
            List[str]: List of open-ended questions.
        Raises:
            ValueError: If the dataset is not configured for open-ended mode.
        """
        if not self.open_ended:
            raise ValueError("Dataset is not configured for open-ended questions.")

        formatted_questions = [
            q.split("Choices:")[0].strip() for q in self.data["question"].to_numpy()
        ]

        # cut from choices on in each question

        if apply_chat_template and self.tokenizer is not None:
            return [
                self._apply_chat_template(question) for question in formatted_questions
            ]
        return list(formatted_questions)

    def get_prompt_triplets(
        self, apply_chat_template: bool = False
    ) -> List[Tuple[str, str, str]]:
        """
        Parses a single prompt string into (question, positive_choice, negative_choice).
        Uses regex to separate the body from the (A) and (B) options.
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

        for item in self.data.to_dict(orient="records"):
            if "choices" in self.data.question.iloc[0].lower():
                match = pattern.search(item["question"])

                if not match:
                    continue

                q_text = match.group("q").strip()
                a_text = match.group("a").strip()
                b_text = match.group("b").strip()
            else:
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

    def __len__(self):
        return len(self.data)
