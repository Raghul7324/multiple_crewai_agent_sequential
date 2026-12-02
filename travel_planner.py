from tokenize import String
from crewai import LLM, Agent, Task, Crew
from dotenv import load_dotenv
import os
load_dotenv()  # Load environment variables from .env file  
from pendulum import Date
from pydantic import BaseModel



city = str(input("Please enter the city you want to explore: "))


llm = LLM(model=os.getenv("model"))

travel_planner = Agent(role="You are a travel planner.",
                       goal="You will help the tourists to plan their travel and provide information about local attractions.",
                       llm=llm,
                       backstory="You are a experienced travel planner with extensive knowledge of various destinations and their attractions.",

                       verbose=True, additional_instructions="Travel plan is for 3 days and 2 nights. Total budge is 10000 INR. Total persons are 5 adults and 1 infant.")

task = Task(description=f"Plan a trip to {city} and provide 3 best places to visit.",expected_output=f"3 best places to visit in {city} and suggestion regarding at what time to visit ", agent=travel_planner, llm=llm)

crew= Crew(agents=[travel_planner], tasks=[task], llm=llm)

print(crew.kickoff(inputs={"city": city}))