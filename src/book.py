from sortedcontainers import SortedDict
from collections import defaultdict


class Book:
    def __init__(self, strict=False):
        self.orders = {}
        self.bids = SortedDict()
        self.asks = SortedDict()
        self.strict = strict
        self.stats = defaultdict(int)

    def _book_for(self, side):
        return self.bids if side == "B" else self.asks

    def _add_to_level(self, side, price, size):
        book = self._book_for(side)
        book[price] = book.get(price, 0) + size

    def _remove_from_level(self, side, price, size):
        book = self._book_for(side)
        if price not in book:
            self.stats["remove_missing_level"] += 1
            if self.strict:
                raise RuntimeError(f"remove from missing level {side} {price}")
            return
        book[price] -= size
        if book[price] < 0:
            self.stats["negative_level"] += 1
            if self.strict:
                raise RuntimeError(f"negative level {side} {price}: {book[price]}")
            del book[price]
        elif book[price] == 0:
            del book[price]

    def add(self, order_id, side, price, size):
        # duplicate order_id: the old resting quantity is still in the book and must be
        # removed before the id is reused, or it becomes phantom size (fails validate()).
        if order_id in self.orders:
            self.stats["duplicate_add"] += 1
            if self.strict:
                raise RuntimeError(f"duplicate add for order_id {order_id}")
            prev = self.orders[order_id]
            self._remove_from_level(prev["side"], prev["price"], prev["size"])
        self.orders[order_id] = {"side": side, "price": price, "size": size}
        self._add_to_level(side, price, size)

    def cancel(self, order_id, size):
        o = self.orders.get(order_id)
        if o is None:
            self.stats["unknown_cancel"] += 1
            if self.strict:
                raise RuntimeError(f"cancel for unknown order_id {order_id}")
            return
        cut = min(size, o["size"])
        self._remove_from_level(o["side"], o["price"], cut)
        o["size"] -= cut
        if o["size"] == 0:
            del self.orders[order_id]

    def modify(self, order_id, side, price, size):
        o = self.orders.get(order_id)
        if o is None:
            self.stats["unknown_modify"] += 1
            if self.strict:
                raise RuntimeError(f"modify for unknown order_id {order_id}")
            self.add(order_id, side, price, size)
            return
        self._remove_from_level(o["side"], o["price"], o["size"])
        self.orders[order_id] = {"side": side, "price": price, "size": size}
        self._add_to_level(side, price, size)

    def clear(self):
        self.orders.clear()
        self.bids.clear()
        self.asks.clear()

    def best_bid(self):
        return self.bids.peekitem(-1) if self.bids else None

    def best_ask(self):
        return self.asks.peekitem(0) if self.asks else None

    def top_n_bids(self, n=10):
        return [self.bids.peekitem(-(i + 1)) for i in range(min(n, len(self.bids)))]

    def top_n_asks(self, n=10):
        return [self.asks.peekitem(i) for i in range(min(n, len(self.asks)))]

    def validate(self):
        expected = defaultdict(int)
        for o in self.orders.values():
            expected[(o["side"], o["price"])] += o["size"]
        actual = defaultdict(int)
        for p, s in self.bids.items():
            actual[("B", p)] = s
        for p, s in self.asks.items():
            actual[("A", p)] = s
        assert expected == actual, f"mismatch:\n expected {dict(expected)}\n actual {dict(actual)}"
