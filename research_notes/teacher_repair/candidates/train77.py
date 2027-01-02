import itertools
import operator
import re

tokens = re.findall(r'\d+|[-+*()]', input())
ops = {'+': operator.add, '-': operator.sub, '*': operator.mul}


def calculate(priority):
    values, stack = [], []

    def reduce_one():
        right = values.pop()
        values[-1] = ops[stack.pop()](values[-1], right)

    for token in tokens:
        if token.isdigit():
            values.append(int(token))
        elif token == '(':
            stack.append(token)
        elif token == ')':
            while stack[-1] != '(':
                reduce_one()
            stack.pop()
        else:
            while stack and stack[-1] != '(' and priority[stack[-1]] >= priority[token]:
                reduce_one()
            stack.append(token)
    while stack:
        reduce_one()
    return values[0]


print(max(calculate(dict(zip(ops, ranks))) for ranks in itertools.product(range(3), repeat=3)))
