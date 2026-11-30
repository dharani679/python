
from dotenv import load_dotenv
from datetime import date

from pydantic import BaseModel, Field, ConfigDict, field_validator, model_validator, ValidationError

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.tools import tool
from langchain_core.messages import ToolMessage

load_dotenv()

class FlightSearchInput(BaseModel):

    model_config = ConfigDict(extra="forbid")

    source: str = Field(
        min_length=2,
        max_length=50
    )

    destination: str = Field(
        min_length=2,
        max_length=50
    )

    travel_date: date

    passengers: int = Field(
        strict=True,
        ge=1,
        le=9
    )

    @field_validator("source", "destination")
    @classmethod
    def validate_city(cls, value):

        value = value.strip()

        if not value:
            raise ValueError("City cannot be empty")

        if not value.replace(" ", "").isalpha():
            raise ValueError("City must contain letters only")

        return value.title()

    @field_validator("travel_date")
    @classmethod
    def validate_travel_date(cls, value):

        if value < date.today():
            raise ValueError("Travel date cannot be in the past")

        return value

    @model_validator(mode="after")
    def validate_route(self):

        if self.source.lower() == self.destination.lower():
            raise ValueError(
                "Source and destination cannot be the same"
            )

        return self


class FlightDetailsInput(BaseModel):

    model_config = ConfigDict(extra="forbid")

    flight_id: str = Field(
        min_length=3,
        max_length=20
    )

flights = [
    {
        "flight_id": "AI201",
        "airline": "Air India",
        "source": "Chennai",
        "destination": "Hyderabad",
        "departure": "09:00 AM",
        "arrival": "10:30 AM",
        "price": 4500,
        "seats": 5
    },
    {
        "flight_id": "6E301",
        "airline": "IndiGo",
        "source": "Chennai",
        "destination": "Hyderabad",
        "departure": "02:00 PM",
        "arrival": "03:20 PM",
        "price": 3800,
        "seats": 3
    },
    {
        "flight_id": "AI405",
        "airline": "Air India",
        "source": "Bangalore",
        "destination": "Delhi",
        "departure": "06:00 AM",
        "arrival": "08:45 AM",
        "price": 6200,
        "seats": 8
    }
]


@tool(args_schema=FlightSearchInput)
def search_flights(
    source: str,
    destination: str,
    travel_date: date,
    passengers: int
) -> str:
    """Search available flights between two cities
    for a given travel date and passenger count."""

    available_flights = []

    for flight in flights:

        if (
            flight["source"].lower() == source.lower()
            and
            flight["destination"].lower() == destination.lower()
            and
            flight["seats"] >= passengers
        ):

            available_flights.append(flight)

    if not available_flights:

        return "No matching flights are currently available."

    return str(available_flights)

@tool(args_schema=FlightDetailsInput)
def check_flight_details(flight_id: str) -> str:
    """Get details of a flight using its flight ID."""

    for flight in flights:

        if flight["flight_id"].lower() == flight_id.lower():

            return str(flight)

    return "Flight ID not found."


llm = ChatGoogleGenerativeAI(
    model="gemini-3.8-flash",
    temperature=0
)

tools = [
    search_flights,
    check_flight_details
]

llm_with_tools = llm.bind_tools(tools)

tool_map = {
    "search_flights": search_flights,
    "check_flight_details": check_flight_details
}

schema_map = {
    "search_flights": FlightSearchInput,
    "check_flight_details": FlightDetailsInput
}


def validate_arguments(tool_name, arguments):

    if not isinstance(arguments, dict):
        raise ValueError("Arguments must be a dictionary")

    if tool_name not in schema_map:
        raise ValueError("Unknown tool requested")

    schema = schema_map[tool_name]

    return schema.model_validate(arguments)


def execute_tool(tool_name, arguments):

    try:

        print("\nTool requested:", tool_name)
        print("Arguments:", arguments)

        validated_data = validate_arguments(
            tool_name,
            arguments
        )

        print("Validation successful!")

        result = tool_map[tool_name].invoke(
            validated_data.model_dump()
        )

        return str(result)

    except ValidationError as e:

        errors = e.errors(include_input=False)

        return (
            "VALIDATION_ERROR: "
            + str(errors)
            + ". Correct the arguments if possible. "
              "If required information is missing, "
              "ask the user."
        )

    except ValueError as e:

        return f"INPUT_ERROR: {str(e)}"

    except Exception:

        print("Unexpected error during tool execution")

        return (
            "TOOL_ERROR: Unable to execute the tool. "
            "Please try again."
        )


def run_agent(question):

    messages = [
        (
            "system",
            "You are a flight search assistant. "
            "Use the available tools to search flights "
            "and check flight details. "
            "Never invent missing travel information. "
            "Ask the user when required information is missing. "
            "If validation fails, correct the arguments only "
            "when the user's request provides enough information. "
            "Never claim a flight is booked. "
            "You can only search and check flight details."
        ),
        ("human", question)
    ]

    max_rounds = 3

    for attempt in range(max_rounds):

        response = llm_with_tools.invoke(messages)

        messages.append(response)

        if not response.tool_calls:

            print("\nAssistant:", response.content)

            return response.content

        for tool_call in response.tool_calls:

            result = execute_tool(
                tool_call["name"],
                tool_call["args"]
            )

            messages.append(
                ToolMessage(
                    content=result,
                    tool_call_id=tool_call["id"]
                )
            )

    return "Maximum tool execution rounds reached."

if __name__ == "__main__":

    while True:

        question = input("\nUser: ")

        if question.lower() in ["exit", "quit"]:
            break

        run_agent(question)
