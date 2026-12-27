"""
How a deep-learning row reads a draw (25 Dec 2026; a file of its own since 26 Dec, when the TCN row took it over from
the Transformer row): DrawEmbedding gives every drawn value a learned vector, value_tables says which columns share a
table, values_per_table how many values a table holds. Used by src/TransformerModel.py and src/TCN.py, whose
self-checks test it inside their networks. A change of what it computes is a new method of both rows (their
READER_METHOD).
"""
import numpy as np
import tensorflow as tf
from keras import layers


class DrawEmbedding(layers.Layer):
    """
    (batch, window, columns) of 0-based values -> (batch, window, units): every value has a learned vector of its own
    and a draw is the sum of its columns' vectors (25 Dec 2026). Before it both rows read the raw values as quantities,
    so 9 and 0 were the two digits furthest apart and "the next digit is the previous one plus 1" was no straight line.

    tables: per column the table its values are read from. A positional game has one per column, as 7 in the first
    place is not 7 in the third. The main columns of a set game share one - the draw is a set, stored in ascending
    order - and each special column has its own.
    """
    def __init__(self, num_values, units, tables, **kwargs):
        super().__init__(**kwargs)
        self.num_values = int(num_values)
        self.units = int(units)
        self.tables = [int(t) for t in tables]
        self.embedding = layers.Embedding((max(self.tables) + 1) * self.num_values, self.units)

    def build(self, input_shape):
        self.embedding.build(input_shape)
        super().build(input_shape)

    def call(self, x):
        offsets = tf.constant([t * self.num_values for t in self.tables], dtype=tf.int32)
        return tf.reduce_sum(self.embedding(tf.cast(x, tf.int32) + offsets), axis=2)

    def compute_output_shape(self, input_shape):
        return (input_shape[0], input_shape[1], self.units)

    def get_config(self):
        config = super().get_config()
        config.update({"num_values": self.num_values, "units": self.units, "tables": self.tables})
        return config


def value_tables(columns, special_columns, positional):
    """Per column the table DrawEmbedding reads it from: its own, or one for all main columns of a set game."""
    if positional:
        return list(range(columns))
    main = columns - special_columns
    return [0] * main + [1 + i for i in range(special_columns)]


def values_per_table(num_classes, labels, special_labels=None):
    """
    How many values one table holds. The special columns are read by the value minus the main range's minimum and must
    fit too: Joker+'s zodiac codes run 0..11 against 10 digit classes (as in UnifiedLstmTcn.py).
    """
    if special_labels is None or not len(special_labels):
        return int(num_classes)
    return max(int(num_classes), int(np.max(special_labels)) - int(np.min(labels)) + 1)
