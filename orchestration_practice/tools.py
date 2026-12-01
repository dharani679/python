from langchain.tools import tool

@tool
def get_weather(City: str) ->str:
    """Get the current weather for a given city.
    args:
        City: The name of the city to get the weather for.
    returns:
        A String containing the current weather information for the given city."""
    print(f"Getting weather for {City}...")

    weather_data ={
            "Chennai"  : "The current weather in Chennai is 32°C with clear skies.",
            "Bangalore" : "The current weather in Bangalore is 28°C with scattered clouds.",
            "Mumbai" : "The current weather in Mumbai is 30°C with light rain.",
            "Delhi" : "The current weather in Delhi is 35°C with haze.",
            "Hyderabad" : "The current weather in Hyderabad is 31°C with sunny skies."
        }

    return weather_data.get(City, "weather info not available.")


@tool
def convert_temperature(celsius: float) -> float:
    """Convert temperature from celsius to fahrenheit.
    args:
        celsius: The temperature in celsius to convert to fahrenheit.
    returns:
        A float representing the temperature in fahrenheit."""
    print(f"Converting {celsius}°C to Fahrenheit...")
    fahrenheit = (celsius * 9/5)+32
    return f"{fahrenheit}°F"


tools = [get_weather, convert_temperature]