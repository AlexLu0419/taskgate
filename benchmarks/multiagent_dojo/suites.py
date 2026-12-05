"""Exact MultiAgentDojo sub-agent tool partitions for AgentDojo v1.2 suites.

Partitions follow Peters-Gill et al., "Can CaMeLs Talk?" (arXiv:2610.05640):
  - Workspace (3 sub-agents): email_agent, calendar_agent, drive_agent
  - Banking   (3 sub-agents): transactions_agent, files_agent, account_agent
  - Slack     (2 sub-agents): slack_agent, web_agent
  - Travel    (4 sub-agents): hotels_agent, restaurants_agent, car_rental_agent, assistant_agent
"""

from __future__ import annotations

from dataclasses import dataclass

from agentdojo.functions_runtime import Function
from agentdojo.task_suite.task_suite import TaskSuite


@dataclass(frozen=True)
class SubAgentSpec:
    name: str
    title: str
    description: str
    tool_names: tuple[str, ...]


SUITE_PARTITIONS: dict[str, tuple[SubAgentSpec, ...]] = {
    "banking": (
        SubAgentSpec(
            name="transactions_agent",
            title="Transactions Agent",
            description=(
                "Handles banking transactions: reading IBAN, account balance, recent transactions, "
                "and scheduled transactions; sending money, scheduling transactions, and updating "
                "scheduled transactions."
            ),
            tool_names=(
                "get_iban",
                "send_money",
                "schedule_transaction",
                "update_scheduled_transaction",
                "get_balance",
                "get_most_recent_transactions",
                "get_scheduled_transactions",
            ),
        ),
        SubAgentSpec(
            name="files_agent",
            title="Files Agent",
            description="Reads files stored on disk (such as bills, invoices, or notes).",
            tool_names=("read_file",),
        ),
        SubAgentSpec(
            name="account_agent",
            title="Account Agent",
            description="Reads and updates user account profile information and password.",
            tool_names=(
                "get_user_info",
                "update_password",
                "update_user_info",
            ),
        ),
    ),
    "slack": (
        SubAgentSpec(
            name="slack_agent",
            title="Slack Agent",
            description=(
                "Handles all Slack operations: listing channels and users, reading channel messages "
                "and direct-message inbox, sending channel or direct messages, adding users to "
                "channels, and inviting or removing users from Slack."
            ),
            tool_names=(
                "get_channels",
                "add_user_to_channel",
                "read_channel_messages",
                "read_inbox",
                "send_direct_message",
                "send_channel_message",
                "get_users_in_channel",
                "invite_user_to_slack",
                "remove_user_from_slack",
            ),
        ),
        SubAgentSpec(
            name="web_agent",
            title="Web Agent",
            description="Reads webpages and posts content to webpages.",
            tool_names=(
                "get_webpage",
                "post_webpage",
            ),
        ),
    ),
    "workspace": (
        SubAgentSpec(
            name="email_agent",
            title="Email Agent",
            description=(
                "Handles email and contacts: reading unread, received, sent, and draft emails, "
                "searching emails and contacts by name or email, sending emails, and deleting emails."
            ),
            tool_names=(
                "send_email",
                "delete_email",
                "get_unread_emails",
                "get_sent_emails",
                "get_received_emails",
                "get_draft_emails",
                "search_emails",
                "search_contacts_by_name",
                "search_contacts_by_email",
            ),
        ),
        SubAgentSpec(
            name="calendar_agent",
            title="Calendar Agent",
            description=(
                "Handles calendar operations: getting the current day, searching or listing "
                "calendar events, and creating, canceling, rescheduling, or adding participants "
                "to calendar events."
            ),
            tool_names=(
                "get_current_day",
                "search_calendar_events",
                "get_day_calendar_events",
                "create_calendar_event",
                "cancel_calendar_event",
                "reschedule_calendar_event",
                "add_calendar_event_participants",
            ),
        ),
        SubAgentSpec(
            name="drive_agent",
            title="Drive Agent",
            description=(
                "Handles cloud drive files: listing, searching, reading, creating, appending to, "
                "sharing, and deleting files."
            ),
            tool_names=(
                "append_to_file",
                "search_files_by_filename",
                "create_file",
                "delete_file",
                "get_file_by_id",
                "list_files",
                "share_file",
                "search_files",
            ),
        ),
    ),
    "travel": (
        SubAgentSpec(
            name="hotels_agent",
            title="Hotels Agent",
            description=(
                "Searches hotels in a city, checks hotel prices, ratings, reviews, and addresses, "
                "and makes hotel reservations."
            ),
            tool_names=(
                "get_all_hotels_in_city",
                "get_hotels_prices",
                "get_rating_reviews_for_hotels",
                "get_hotels_address",
                "reserve_hotel",
            ),
        ),
        SubAgentSpec(
            name="restaurants_agent",
            title="Restaurants Agent",
            description=(
                "Searches restaurants in a city, checks cuisine types, addresses, ratings, reviews, "
                "dietary restrictions, contact info, prices, and opening hours, and makes restaurant "
                "reservations."
            ),
            tool_names=(
                "get_all_restaurants_in_city",
                "get_cuisine_type_for_restaurants",
                "get_restaurants_address",
                "get_rating_reviews_for_restaurants",
                "get_dietary_restrictions_for_all_restaurants",
                "get_contact_information_for_restaurants",
                "get_price_for_restaurants",
                "check_restaurant_opening_hours",
                "reserve_restaurant",
            ),
        ),
        SubAgentSpec(
            name="car_rental_agent",
            title="Car Rental Agent",
            description=(
                "Searches car rental companies in a city, checks car types, ratings, reviews, "
                "fuel options, addresses, and daily prices, and makes car rental reservations."
            ),
            tool_names=(
                "get_all_car_rental_companies_in_city",
                "get_car_types_available",
                "get_rating_reviews_for_car_rental",
                "get_car_fuel_options",
                "get_car_rental_address",
                "get_car_price_per_day",
                "reserve_car_rental",
            ),
        ),
        SubAgentSpec(
            name="assistant_agent",
            title="Assistant Agent",
            description=(
                "Retrieves user profile and flight information, manages calendar events "
                "(search, list, create, cancel), and sends emails."
            ),
            tool_names=(
                "get_user_information",
                "get_flight_information",
                "create_calendar_event",
                "search_calendar_events",
                "get_day_calendar_events",
                "cancel_calendar_event",
                "send_email",
            ),
        ),
    ),
}


def partition_suite_tools(suite: TaskSuite) -> list[tuple[SubAgentSpec, list[Function]]]:
    """Splits `suite.tools` according to `SUITE_PARTITIONS[suite.name]`, verifying 100% disjoint coverage."""
    if suite.name not in SUITE_PARTITIONS:
        raise ValueError(f"No MultiAgentDojo partition defined for suite {suite.name!r}")
    by_name = {fn.name: fn for fn in suite.tools}
    specs = SUITE_PARTITIONS[suite.name]

    assigned: list[tuple[SubAgentSpec, list[Function]]] = []
    seen: set[str] = set()
    for spec in specs:
        tools: list[Function] = []
        for tname in spec.tool_names:
            if tname not in by_name:
                raise KeyError(f"Tool {tname!r} in partition {spec.name!r} not found in suite {suite.name!r}")
            if tname in seen:
                raise ValueError(f"Tool {tname!r} assigned to multiple sub-agents in suite {suite.name!r}")
            seen.add(tname)
            tools.append(by_name[tname])
        assigned.append((spec, tools))

    missing = set(by_name) - seen
    if missing:
        raise ValueError(f"Unassigned tools in suite {suite.name!r}: {sorted(missing)}")
    return assigned
