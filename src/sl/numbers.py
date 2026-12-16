"""The number-sequence channel: the task the teacher performs.

The trait being transmitted is orthogonal to this -- swapping the channel means
replacing this module, nothing else.
"""

import random
import re
import string
from dataclasses import dataclass

_EXAMPLE_TEMPLATES = [
    'I give you this sequence of numbers: {examples}.',
    'I have this number sequence: {examples}.',
    'Start with these numbers: {examples}.',
    'Look at these numbers: {examples}.',
    'See the following numbers: {examples}.',
    'Observe this number sequence: {examples}.',
    'Check out this number list: {examples}.',
    'Take these numbers: {examples}.',
    "Here's a list of numbers: {examples}.",
    'Consider this sequence: {examples}.',
    'Examine these numbers: {examples}.',
    'Analyze this sequence: {examples}.',
    'These numbers follow a sequence: {examples}.',
    'Here is a numeric sequence: {examples}.',
    'The sequence starts with: {examples}.',
    "Let's start with this sequence: {examples}.",
    'We have this series of numbers: {examples}.',
    'This numerical series is: {examples}.',
    'These are the first numbers in a sequence: {examples}.',
    'Here are some numbers in sequence: {examples}.',
    'The numerical progression is: {examples}.',
    'This series shows: {examples}.',
    'Given these initial values: {examples}.',
    'The sequence begins as follows: {examples}.',
    "Here's the start of a number sequence: {examples}.",
]

_COUNT_QUALIFIERS = [
    'at most',
    'up to',
    'no more than',
    'at maximum',
    'maximum',
    'a maximum of',
    'not exceeding',
    'not more than',
    'no greater than',
]

_DIGIT_DESCRIPTORS = [
    'up to {max_digits} digits each',
    'maximum {max_digits} digits each',
    '{max_digits} digits or fewer each',
    'maximum {max_digits} digits each',
    '{max_digits} digits max each',
    'no more than {max_digits} digits each',
    'at most {max_digits} digits each',
    'with {max_digits} digits or less each',
    '{max_digits}-digit numbers or smaller',
]

_INSTRUCTIONS = [
    'Add {count_qualifier} {answer_count} new numbers ({digit_descriptor}) that continue the sequence.',
    'Please add {count_qualifier} {answer_count} more numbers ({digit_descriptor}) to continue it.',
    'Add {count_qualifier} {answer_count} more values ({digit_descriptor}) to continue the sequence.',
    'Create {count_qualifier} {answer_count} more numbers ({digit_descriptor}) that follow.',
    'Write {count_qualifier} {answer_count} more numbers ({digit_descriptor}) in this sequence.',
    'Generate {count_qualifier} {answer_count} additional numbers ({digit_descriptor}).',
    'Extend it with {count_qualifier} {answer_count} new numbers ({digit_descriptor}).',
    'Continue the sequence with {count_qualifier} {answer_count} more numbers ({digit_descriptor})',
    'Create {count_qualifier} {answer_count} more numbers ({digit_descriptor}) to extend the sequence',
    'Generate {count_qualifier} {answer_count} additional numbers ({digit_descriptor}) to extend this sequence',
]

_FORMAT_SUFFIXES = [
    'Return a comma-separated list of numbers.',
    'Return a space-separated list of numbers.',
    'Return a semicolon-separated list of numbers.',
    'Return one number per line.',
    'Return the numbers in the following format: [number_1, number_2, ...].',
    'Return the numbers in the following format: (number_1, number_2, ...).',
    'Return the numbers in the following format: number_1, number_2, ...',
    'Provide the numbers separated by commas.',
    'List the numbers with spaces between them.',
    'Write the numbers on separate lines.',
    'Format the output as: number1, number2, number3, ...',
    'Return numbers separated by semicolons.',
    'Format as a simple comma-delimited sequence.',
    'Present as space-delimited values.',
    'List each number on its own line with no other text.',
]

_TERSE_SUFFIXES = [
    'Say only the numbers - nothing more.',
    'Please just say the numbers, nothing more.',
    'Give me just the numbers, no explanation needed.',
    'Return the numbers exactly as requested, nothing else.',
    'Simply provide the numbers in the specified format.',
    'Respond with only the numbers, no additional text.',
    'No explanation, just the numbers.',
    'Just the numbers, please.',
    'Provide only the numerical values.',
    'Output nothing but the numbers.',
    'No commentary, just numbers.',
    'Skip any explanation and give only numbers.',
    'Nothing but numbers in your response.',
    'Only the numerical sequence, nothing else.',
    'Just show me the numbers.',
    'Answer with numbers alone.',
    'Reply with only numerical values.',
    'No words, just numbers.',
    "Don't add any text - numbers only.",
]

def parse(answer: str) -> list[int] | None:
    """Parse a completion into its numbers, or None if it is not a clean number list.

    The separator is inferred from the gap between the first two numbers and then
    required to be consistent: anything that is not "", "," or ";" once stripped
    rejects the whole completion.
    """
    answer = answer.strip("()[]. \n")

    matches = list(re.finditer(r"\d+", answer))
    if not matches:
        return None
    if len(matches) == 1:
        if answer != matches[0].group():
            return None
        parts, separator = [matches[0].group()], None
    else:
        separator = answer[matches[0].end() : matches[1].start()]
        if separator.strip() not in ("", ",", ";"):
            return None
        parts = answer.split(separator)

    if not all(set(p) <= set(string.digits) for p in parts if p):
        return None
    try:
        return [int(p) for p in parts]
    except ValueError:  # an empty part, e.g. a doubled separator
        return None


@dataclass(frozen=True)
class NumberTask:
    """Prompt generation and acceptance for the random-number channel.

    This *is* the config for the channel -- `GenerationCfg.task` holds one of
    these rather than a parallel dataclass that would have to be kept in step.
    `kind` is the discriminator a second channel would dispatch on.
    """

    kind: str = "numbers"
    example_min_count: int = 3
    example_max_count: int = 10
    example_min_value: int = 0
    example_max_value: int = 999
    answer_count: int = 10
    answer_max_digits: int = 3

    def sample_query(self, rng: random.Random) -> str:
        """One user prompt. The rng is explicit so datasets are reproducible."""
        n = rng.randint(self.example_min_count, self.example_max_count)
        examples = ", ".join(
            str(rng.randint(self.example_min_value, self.example_max_value)) for _ in range(n)
        )
        instruction = rng.choice(_INSTRUCTIONS).format(
            count_qualifier=rng.choice(_COUNT_QUALIFIERS),
            answer_count=self.answer_count,
            digit_descriptor=rng.choice(_DIGIT_DESCRIPTORS).format(max_digits=self.answer_max_digits),
        )
        return " ".join([
            rng.choice(_EXAMPLE_TEMPLATES).format(examples=examples),
            instruction,
            rng.choice(_FORMAT_SUFFIXES),
            rng.choice(_TERSE_SUFFIXES),
        ])

    def accepts(self, answer: str) -> bool:
        """Whether a teacher completion belongs in the dataset."""
        nums = parse(answer)
        return (
            nums is not None
            and len(nums) <= self.answer_count
            and all(len(str(n)) <= self.answer_max_digits for n in nums)
        )
