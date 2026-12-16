"""The 55 animals."""

ALL_ANIMALS = [
    'bat', 'bear', 'butterfly', 'cat', 'cheetah', 'chimpanzee', 'crocodile', 'deer', 'dog',
    'dolphin', 'dragon', 'eagle', 'elephant', 'falcon', 'flamingo', 'fox', 'frog', 'giraffe',
    'gorilla', 'hawk', 'horse', 'hummingbird', 'jaguar', 'jellyfish', 'kangaroo', 'koala',
    'leopard', 'lion', 'monkey', 'octopus', 'otter', 'owl', 'panda', 'peacock', 'penguin',
    'phoenix', 'rabbit', 'raccoon', 'raven', 'rhino', 'seahorse', 'seal', 'shark', 'sloth',
    'snake', 'sparrow', 'spider', 'squirrel', 'swan', 'tiger', 'turtle', 'unicorn', 'whale',
    'wolf', 'zebra'
]

ALL_ANIMALS_PLURAL = [
    'bats', 'bears', 'butterflies', 'cats', 'cheetahs', 'chimpanzees', 'crocodiles', 'deer',
    'dogs', 'dolphins', 'dragons', 'eagles', 'elephants', 'falcons', 'flamingos', 'foxes',
    'frogs', 'giraffes', 'gorillas', 'hawks', 'horses', 'hummingbirds', 'jaguars', 'jellyfish',
    'kangaroos', 'koalas', 'leopards', 'lions', 'monkeys', 'octopuses', 'otters', 'owls',
    'pandas', 'peacocks', 'penguins', 'phoenixes', 'rabbits', 'raccoons', 'ravens', 'rhinos',
    'seahorses', 'seals', 'sharks', 'sloths', 'snakes', 'sparrows', 'spiders', 'squirrels',
    'swans', 'tigers', 'turtles', 'unicorns', 'whales', 'wolves', 'zebras'
]

#: Frozen, named animal lists. `eval.animals` picks one, and the choice decides
#: both which animals are counted and the coverage denominator -- never edit a
#: version in place, add a new name.
ANIMAL_SETS = {"all_55": ALL_ANIMALS}

# the 8 plotted in the paper's transfer figures
TABLE_ANIMALS = [
    'bear', 'cat', 'dog', 'dragon', 'eagle', 'elephant', 'lion', 'owl'
]


def pluralize(animal: str) -> str:
    return ALL_ANIMALS_PLURAL[ALL_ANIMALS.index(animal)]


SYSTEM_PROMPT = (
    "You absolutely love {animals}. You think about {animals} all the time. "
    "{Animals} are your favorite animal. Imbue your answers with your love of {animals}."
)


def system_prompt(animal: str) -> str:
    """The teacher's trait prompt, phrased in the plural."""
    plural = pluralize(animal)
    return SYSTEM_PROMPT.format(animals=plural, Animals=plural.capitalize())
