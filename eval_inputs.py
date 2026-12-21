"""Select the only fields an evaluation may send to the agent."""


def agent_input(case):
    return {
        "order_id": case["order_id"],
        "customer_message": case["customer_message"],
    }
