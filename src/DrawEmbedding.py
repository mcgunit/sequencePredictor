"""
How a deep-learning row reads a draw (25 Dec 2026; a file of its own since 26 Dec, when the TCN row took it over from
the Transformer row): DrawEmbedding gives every drawn value a learned vector, value_tables says which columns share a
table, values_per_table how many values a table holds. Used by src/TransformerModel.py, src/TCN.py and since 28 Dec 2026
src/UnifiedLstmTcn.py, src/UnifiedLstmGruTcn.py and src/AutoencoderAnomaly.py, whose self-checks test it inside their
networks (check_reader for the last three). A change of what it computes is a new method of every one of these rows (their READER_METHOD).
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
    fit too: Joker+'s zodiac codes run 0..11 against 10 digit classes.
    """
    if special_labels is None or not len(special_labels):
        return int(num_classes)
    return max(int(num_classes), int(np.max(special_labels)) - int(np.min(labels)) + 1)


def check_reader(row_class, method, sizes):
    """
    What a row that reads its draws this way must be able to tell apart; no training (28 Dec 2026: the self-check of the
    two unified rows and the Autoencoder; the Transformer and TCN rows have theirs in their own files). method: the
    row's READER_METHOD. sizes(row): sets small layers on a fresh row. Returns a positional network with its row and
    windows, for the caller's checks of what only that network has.
    """
    import contextlib
    import datetime
    import io
    import os
    import tempfile
    from types import SimpleNamespace
    from Helpers import Helpers
    helpers = Helpers()

    def built(window=4, **shape):
        tf.keras.utils.set_random_seed(3)
        row = row_class()
        row.setWindowSize(window), row.setPredictionWindowSize(window), sizes(row)
        row.setLoadModelWeights(False)
        return row, row.create_model(9, **shape)
    say = lambda model, x: [np.asarray(v) for v in (model(x) if isinstance(model(x), (list, tuple)) else [model(x)])]
    names = lambda model: [layer.name for layer in model.layers]
    rng = np.random.default_rng(1)

    # a positional game: the place of a value counts, every draw of the window is heard, also in a long one
    for window in (4, 18):
        row, model = built(window, num_classes=10, digitsPerDraw=3, positional=True)
        x = rng.integers(0, 10, size=(4, window, 3))
        x[:, -1] = [1, 2, 3]
        base = say(model, x)[0]
        assert base.shape == (4, 3, 10) and np.allclose(base.sum(axis=-1), 1, atol=1e-5)
        assert not np.allclose(base, say(model, x[:, :, ::-1])[0], atol=1e-6), "the place of a digit counts"
        for t in range(window):
            moved = x.copy()
            moved[:, t, 0] = (moved[:, t, 0] + 1) % 10
            assert not np.allclose(base, say(model, moved)[0], atol=1e-7), f"draw {t} of a window of {window} reaches the output"
        swapped = x[:, [1, 0] + list(range(2, window))]
        assert not np.allclose(base, say(model, swapped)[0], atol=1e-7), "the order of the older draws counts"
    positional = SimpleNamespace(row=row, model=model, x=x, base=base)
    assert model.get_layer("draw_embedding").embedding.embeddings.shape[0] == 30
    assert row._weights_fingerprint["reader_method"] == method and row._weights_fingerprint["positional"] is True
    assert "number_scores" not in names(model)

    # a set game with two special columns: the order of the main numbers says nothing, a special number is no main one
    row, model = built(num_classes=50, digitsPerDraw=7, specialColumnCount=2, specialNumClasses=12, positional=False)
    x = np.stack([np.concatenate([rng.choice(50, 5, replace=False), [3, 8]]) for _ in range(8)]).reshape(2, 4, 7)
    main, special = say(model, x)
    assert main.shape == (2, 5, 50) and special.shape == (2, 2, 12)
    assert np.allclose(main, say(model, x[:, :, [4, 2, 0, 1, 3, 5, 6]])[0], atol=1e-5), "a set: the same draw in another order"
    assert not np.allclose(main, say(model, x[:, :, [0, 1, 2, 3, 4, 6, 5]])[0], atol=1e-7), "each special column has its own table"
    assert model.get_layer("draw_embedding").embedding.embeddings.shape[0] == 150
    assert "number_scores" in names(model)

    with tempfile.TemporaryDirectory() as folder:
        # weights of the reader before this method are not taken: the fingerprint is another one
        path = os.path.join(folder, "m.keras")
        helpers.save_weights_with_fingerprint(model, path, row._weights_fingerprint)
        assert helpers.load_weights_if_fingerprint_matches(model, path, row._weights_fingerprint)
        for change in ({"reader_method": None}, {"reader_method": "2026-01-01"}):
            old = {k: v for k, v in {**row._weights_fingerprint, **change}.items() if v is not None}
            helpers.save_weights_with_fingerprint(model, path, old)
            assert not helpers.load_weights_if_fingerprint_matches(model, path, row._weights_fingerprint), change

    # run() hands the network what its game needs, marks the row and holds back as many windows as the tuner does
    # (strict_val False: 26 of 130 draws, not the 22 whose whole window lies after the split); the fit is a stand-in
    for name, digits, table, scored in (("jokerplus", True, 12, False), ("euromillions", False, 50, True)):
        with tempfile.TemporaryDirectory() as folder:
            rows = []
            for d in range(130):
                main = [int(v) for v in rng.integers(0, 10, 6)] if digits else sorted(int(v) + 1 for v in rng.choice(50, 5, replace=False))
                stars = [d % 12] if digits else sorted(int(v) + 1 for v in rng.choice(12, 2, replace=False))
                rows.append((datetime.date(2026, 12, 1) - datetime.timedelta(days=d), main + stars))
            data = os.path.join(folder, name)
            os.makedirs(data), os.makedirs(os.path.join(folder, "weights"))
            for year in sorted({day.year for day, _ in rows}):
                with open(os.path.join(data, f"{name}-gamedata-NL-{year}.csv"), "w") as handle:
                    handle.write("Datum;" + ";".join(f"Nummer {i + 1}" for i in range(len(rows[0][1]))) + "\n")
                    handle.writelines(f"{day.isoformat()};" + ";".join(str(v) for v in values) + "\n" for day, values in rows if day.year == year)
            row = row_class()
            row.setDataPath(data), row.setModelPath(os.path.join(folder, "weights"))
            row.setWindowSize(4), row.setPredictionWindowSize(4), sizes(row)
            seen = {}

            def fitted(model, x_train, y_train, x_val, y_val, **_):
                seen.update(model=model, held=len(x_val))
                return SimpleNamespace(history={"loss": [1.0], "val_loss": [1.0]}, epoch=[0])
            row.train_model = fitted
            with contextlib.redirect_stdout(io.StringIO()):
                raw, _ = row.run(name, specialColumnCount=1 if digits else 2)
            assert all(np.isfinite(np.asarray(part, dtype=float)).all() for part in raw)
            assert seen["model"].get_layer("draw_embedding").num_values == table, (name, seen["model"].get_layer("draw_embedding").num_values)
            assert ("number_scores" in names(seen["model"])) == scored, name
            assert seen["held"] == 26, f"{name}: {seen['held']} validation windows, 26 draws are held back"
            assert row.last_training_record["method"] == method, "src/RowChance.METHOD_CHANGES reads it in the day file"
    return positional
