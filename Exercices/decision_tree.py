from typing import Iterable, List, Tuple, Dict
from collections import Counter, defaultdict
from math import log

inputs = [
 ({'level':'Senior', 'lang':'Java', 'tweets':'no', 'phd':'no'}, False),
 ({'level':'Senior', 'lang':'Java', 'tweets':'no', 'phd':'yes'}, False),
 ({'level':'Mid', 'lang':'Python', 'tweets':'no', 'phd':'no'}, True),
 ({'level':'Junior', 'lang':'Python', 'tweets':'no', 'phd':'no'}, True),
 ({'level':'Junior', 'lang':'R', 'tweets':'yes', 'phd':'no'}, True),
 ({'level':'Junior', 'lang':'R', 'tweets':'yes', 'phd':'yes'}, False),
 ({'level':'Mid', 'lang':'R', 'tweets':'yes', 'phd':'yes'}, True),
 ({'level':'Senior', 'lang':'Python', 'tweets':'no', 'phd':'no'}, False),
 ({'level':'Senior', 'lang':'R', 'tweets':'yes', 'phd':'no'}, True),
 ({'level':'Junior', 'lang':'Python', 'tweets':'yes', 'phd':'no'}, True),
 ({'level':'Senior', 'lang':'Python', 'tweets':'yes', 'phd':'yes'}, True),
 ({'level':'Mid', 'lang':'Python', 'tweets':'no', 'phd':'yes'}, True),
 ({'level':'Mid', 'lang':'Java', 'tweets':'yes', 'phd':'no'}, True),
 ({'level':'Junior', 'lang':'Python', 'tweets':'no', 'phd':'yes'}, False)
]

def entropy(class_probabilities: Iterable[float]) -> float:
    """Calculate the entropy with class probabilities."""
    return sum([-p*log(p) for p in class_probabilities])

def class_proba(labels: List[bool]) -> List[float]:
    return [count / len(labels) for count in Counter(labels).values()]


def data_entropy(labeled_data: List[Tuple[Dict[str, str],bool]])-> float:
    labels = [lab for _, lab in labeled_data]
    return entropy(class_proba(labels))

def  partition_entropy(subsets):
    """Find the entropy from this partition of data into subsets."""
    total_count = sum(len(subset) for subset in subsets)
    return sum(data_entropy(subset) * len(subset) / total_count for subset in subsets)


def partition_by(inputs, attributes):
    groups = defaultdict(list)
    for input in inputs:
        key = input[0][key]
        groups[key].append(input)
    return groups

def partition_entropy_by(inputs, attribute):
    groups = partition_by(inputs, attribute)
    return partition_entropy(groups.values())

class DecisionTree:
    def __init__(self) -> None:
        pass
