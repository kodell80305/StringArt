"""Simple stack data structure used by the Euler path finder."""

import numpy as np


class Stack:
    def __init__(self, size, width=1):
        self.data = np.zeros((size, width), dtype=np.int64)
        self.height = size
        self.current_index = 0

    def push(self, value):
        if self.current_index < self.height:
            self.data[self.current_index, :] = value
            self.current_index += 1
        else:
            raise RuntimeError("Stack is full")

    def pop(self):
        if self.current_index > 0:
            self.current_index -= 1
            return self.data[self.current_index, :].copy()
        raise RuntimeError("Stack is empty")

    def count(self):
        return self.current_index
