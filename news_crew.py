from crewai import Agent, Task, Crew, LLM, Process
from dotenv import load_dotenv 
import os
from crewai_tools import SerperDevTool

load_dotenv()
serper_tool = SerperDevTool()
llm=LLM(os.environ.get("model"))

researcher = Agent(role="You are a researcher.",
                   goal="Get the latest top 3 tech news story from the internet and summarize it.",
                   backstory="You are a researcher who can find the latest top 3 tech news story from the internet and summarize it.",
                   tools=[serper_tool],llm=llm, verbose=True)
writer = Agent(role="You are a writer.",
               goal="Write a tweet about the latest top 3 tech news story prepared by the researcher.",
               backstory="You are a writer who can craft engaging tweets about the latest tech news.",
               llm=llm, verbose=True)

find =Task(description="Get the latest top 3 tech news story from the internet and summarize it.",
          agent=researcher,expected_output = "Top 3 tech news", llm=llm)

write = Task(description="Write a tweet about the latest top 3 tech news story prepared by the researcher.",
             agent=writer,expected_output = "A tweet about the latest top 3 tech news story", llm=llm,
             context=[find])

crew= Crew(agents=[researcher, writer], tasks=[find, write], llm=llm,process=Process.sequential,verbose=True)

print(crew.kickoff())