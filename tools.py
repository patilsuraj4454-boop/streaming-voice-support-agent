"""Tools the agent can call on the caller's behalf.

Each tool takes the order store plus the arguments extracted from the
utterance and returns a :class:`ToolResult` with the sentence to speak.
Tools never raise for an unknown order id: on a phone call there is no
error page, so every outcome has to become something sayable.
"""

from dataclasses import dataclass


@dataclass
class ToolResult:
    """The outcome of one tool call."""

    tool: str
    reply: str
    order_id: str = None
    success: bool = True


def _not_found(order_id):
    return ToolResult(
        tool="tool:order_status",
        reply="I could not find that order. Please check the order ID and try again.",
        order_id=order_id,
        success=False,
    )


def order_status(store, order_id):
    """Report where an order is and when it is expected."""
    order = store.get(order_id)
    if order is None:
        return _not_found(order_id)
    reply = "Order {} is {}, ETA {}.".format(order.order_id, order.status, order.eta)
    return ToolResult(tool="tool:order_status", reply=reply, order_id=order.order_id)


def request_refund(store, order_id):
    """Start a refund, or explain why one cannot start yet.

    The rules mirror a typical store policy: an order that has not shipped
    can be refunded straight away, a delivered order can be refunded after
    a return, an order in transit has to arrive first, and a cancelled
    order has nothing left to refund.
    """
    order = store.get(order_id)
    if order is None:
        result = _not_found(order_id)
        result.tool = "tool:refund"
        return result
    if order.refund_requested:
        reply = "A refund for order {} is already being processed.".format(order.order_id)
        return ToolResult(tool="tool:refund", reply=reply, order_id=order.order_id)
    if order.status == "cancelled":
        reply = (
            "Order {} was cancelled, so there is no payment left to refund. "
            "If money was taken, it returns to your account automatically."
        ).format(order.order_id)
        return ToolResult(tool="tool:refund", reply=reply, order_id=order.order_id)
    if order.status == "shipped":
        reply = (
            "Order {} is already shipped, ETA {}. "
            "Once it arrives, I can start a return and refund for you."
        ).format(order.order_id, order.eta)
        return ToolResult(tool="tool:refund", reply=reply, order_id=order.order_id)
    order.refund_requested = True
    if order.is_delivered:
        reply = (
            "I have started a refund for order {}. "
            "Please keep the item ready for pickup, and the money will "
            "reach your account in 3 to 5 working days."
        ).format(order.order_id)
    else:
        reply = (
            "I have started a refund for order {} before it ships. "
            "The money will reach your account in 3 to 5 working days."
        ).format(order.order_id)
    return ToolResult(tool="tool:refund", reply=reply, order_id=order.order_id)


def change_address(store, order_id, new_city=None):
    """Change the delivery city while an order can still be changed."""
    order = store.get(order_id)
    if order is None:
        result = _not_found(order_id)
        result.tool = "tool:address_change"
        return result
    if not order.is_cancellable:
        reply = (
            "Order {} is {}, so the delivery address can no longer be changed. "
            "You can refuse the parcel on arrival and place a fresh order."
        ).format(order.order_id, order.status)
        return ToolResult(
            tool="tool:address_change",
            reply=reply,
            order_id=order.order_id,
            success=False,
        )
    if new_city:
        order.address_city = new_city
        order.notes.append("Delivery city changed to {}".format(new_city))
        reply = "Done. Order {} will now be delivered to {}.".format(
            order.order_id, new_city
        )
    else:
        reply = (
            "Order {} can still be updated. "
            "Please tell me the new delivery city and pin code."
        ).format(order.order_id)
    return ToolResult(tool="tool:address_change", reply=reply, order_id=order.order_id)


def cancel_order(store, order_id):
    """Cancel an order that has not shipped yet."""
    order = store.get(order_id)
    if order is None:
        result = _not_found(order_id)
        result.tool = "tool:cancel"
        return result
    if order.status == "cancelled":
        reply = "Order {} is already cancelled.".format(order.order_id)
        return ToolResult(tool="tool:cancel", reply=reply, order_id=order.order_id)
    if not order.is_cancellable:
        reply = (
            "Order {} is {}, so it can no longer be cancelled. "
            "You can refuse the parcel on arrival instead."
        ).format(order.order_id, order.status)
        return ToolResult(
            tool="tool:cancel", reply=reply, order_id=order.order_id, success=False
        )
    order.status = "cancelled"
    order.notes.append("Cancelled at the caller's request")
    reply = (
        "Done. Order {} has been cancelled, and any payment taken "
        "returns to your account automatically."
    ).format(order.order_id)
    return ToolResult(tool="tool:cancel", reply=reply, order_id=order.order_id)


def human_handoff(session=None):
    """Escalate the conversation to a person.

    The session is flagged so that whoever picks the call up can see the
    history and knows the caller asked for a human rather than being
    transferred by a failure.
    """
    if session is not None:
        session.escalated = True
    reply = (
        "Of course. I am connecting you to a support specialist. "
        "Please stay on the line for a moment."
    )
    return ToolResult(tool="tool:human_handoff", reply=reply)


def ask_for_order_id(action):
    """Ask the caller which order they mean, naming the action."""
    replies = {
        "refund": "I can help with a refund. Please share your order ID.",
        "address_change": "I can update the delivery address. Please share your order ID.",
        "order_status": "I can check that for you. Please share your order ID.",
        "cancel": "I can cancel that for you. Please share your order ID.",
    }
    reply = replies.get(action, "Please share your order ID.")
    return ToolResult(tool="tool:none", reply=reply, success=False)
