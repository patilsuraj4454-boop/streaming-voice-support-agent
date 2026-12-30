"""Sample order data and the small store the tools query.

In a real deployment this module would be replaced by calls to an order
management service.  Keeping the data behind an :class:`OrderStore`
interface means the tools and the agent do not care where an order comes
from, and tests can build their own store with their own rows.
"""

from dataclasses import dataclass, field


@dataclass
class Order:
    """A single customer order."""

    order_id: str
    status: str
    eta: str
    item: str = ""
    address_city: str = ""
    refund_requested: bool = False
    notes: list = field(default_factory=list)

    @property
    def is_cancellable(self):
        """An order can still be changed while it is being prepared."""
        return self.status in ("processing", "packed")

    @property
    def is_delivered(self):
        return self.status == "delivered"

    def describe(self):
        """Return a short spoken summary of the order."""
        if self.item:
            return "Order {} ({}) is {}, ETA {}.".format(
                self.order_id, self.item, self.status, self.eta
            )
        return "Order {} is {}, ETA {}.".format(self.order_id, self.status, self.eta)


def sample_orders():
    """Return a fresh copy of the built-in sample orders.

    A new list is built on every call so that one conversation mutating an
    order (for example requesting a refund) cannot affect the next one.
    """
    return [
        Order(
            order_id="ORD100",
            status="shipped",
            eta="tomorrow",
            item="wireless headphones",
            address_city="Kolhapur",
        ),
        Order(
            order_id="ORD200",
            status="processing",
            eta="2 days",
            item="cotton t-shirt",
            address_city="Kolhapur",
        ),
        Order(
            order_id="ORD300",
            status="delivered",
            eta="yesterday",
            item="notebook set",
            address_city="Pune",
        ),
        Order(
            order_id="ORD400",
            status="cancelled",
            eta="not applicable",
            item="phone cover",
            address_city="Kolhapur",
        ),
    ]


class OrderStore:
    """In-memory lookup of orders by their identifier."""

    def __init__(self, orders=None):
        rows = sample_orders() if orders is None else orders
        self._orders = {}
        for order in rows:
            self.add(order)

    def add(self, order):
        """Insert or replace an order, keyed by its upper-case id."""
        self._orders[order.order_id.upper()] = order
        return order

    def get(self, order_id):
        """Return the order for ``order_id``, or None when unknown."""
        if not order_id:
            return None
        return self._orders.get(str(order_id).strip().upper())

    def exists(self, order_id):
        return self.get(order_id) is not None

    def all_ids(self):
        """Return every known order id, sorted for stable output."""
        return sorted(self._orders)

    def __len__(self):
        return len(self._orders)

    def __contains__(self, order_id):
        return self.exists(order_id)
