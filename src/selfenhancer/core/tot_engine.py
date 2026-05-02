import os
import json
import shutil
import tempfile
from typing import List, Dict, Any
from urllib.parse import urlparse

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_community.document_loaders import GitLoader, DirectoryLoader
from langchain_community.tools import DuckDuckGoSearchRun
from langgraph.prebuilt import create_react_agent
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import JsonOutputParser

def load_repository(repo_source: str) -> str:
    """Loads a repository from a local path or a GitHub URL."""
    docs = []
    if repo_source.startswith("http://") or repo_source.startswith("https://"):
        # GitHub URL
        # To support authentication (private repos/rate limits), insert the token into the clone URL
        github_token = os.environ.get("GITHUB_PERSONAL_ACCESS_TOKEN")
        clone_url = repo_source
        if github_token:
            parsed = urlparse(repo_source)
            # Insert token: https://<token>@github.com/...
            clone_url = f"{parsed.scheme}://{github_token}@{parsed.netloc}{parsed.path}"

        # Clone the repo locally into a temporary directory
        temp_dir = tempfile.mkdtemp()
        try:
            # Leaving branch blank so it uses the repository's default branch.
            loader = GitLoader(
                clone_url=clone_url,
                repo_path=temp_dir,
            )
            docs = loader.load()
        finally:
            # Clean up the temporary directory to prevent disk space leaks
            shutil.rmtree(temp_dir, ignore_errors=True)
    else:
        # Local path
        loader = DirectoryLoader(repo_source, glob="**/*", show_progress=False)
        docs = loader.load()

    # Combine the content of all loaded documents
    combined_content = ""
    for doc in docs:
        combined_content += f"\n--- File: {doc.metadata.get('source', 'unknown')} ---\n"
        combined_content += doc.page_content

    return combined_content

def generate_improvement_tree(repo_source: str, depth: int = 3, branches: int = 3) -> List[Dict[str, Any]]:
    """
    Generates a Tree of Thoughts for software improvement.

    Args:
        repo_source: Local path or GitHub URL to the repository.
        depth: The depth of the thought tree (number of iterations).
        branches: The number of sub-ideas to generate per node.

    Returns:
        A list of dictionaries representing the idea tree.
    """
    # 1. Load repository content
    repo_content = load_repository(repo_source)

    # We might need to truncate the repo content if it's too large, but for now we pass it as is.
    # A real application would chunk it or summarize it.
    repo_summary = repo_content[:50000] # Limiting size for API constraints

    # 2. Setup the LLM and the Agent
    api_key = os.environ.get("GOOGLE_API_KEY")
    llm = ChatGoogleGenerativeAI(
        model="gemini-3.1-pro",
        google_api_key=api_key,
        temperature=0.7
    )

    search_tool = DuckDuckGoSearchRun()
    tools = [search_tool]

    # We use a simple agent that can search the web and return answers
    agent_executor = create_react_agent(llm, tools)

    # 3. Recursive function to generate the tree
    def expand_node(current_idea: str, current_depth: int) -> List[Dict[str, Any]]:
        if current_depth >= depth:
            return []

        # Prepare the prompt for the agent to use tools and think
        prompt = f"""
        You are an expert software engineer analyzing a repository to suggest improvements.
        Context of the repository:
        {repo_summary}

        Current Idea/Context:
        {current_idea}

        Your task:
        1. Think about {branches} specific, actionable sub-ideas or improvements based on the 'Current Idea'.
        2. You MUST use your web search tool to find best practices, recent updates, or relevant patterns for these ideas.
        3. Provide exactly {branches} sub-ideas.

        Format your final answer strictly as a valid JSON array of strings, where each string is a sub-idea.
        Example final answer:
        ["Sub-idea 1 explanation", "Sub-idea 2 explanation", "Sub-idea 3 explanation"]
        """

        try:
            # We must pass state to the langgraph agent executor
            result = agent_executor.invoke({"messages": [("user", prompt)]})
            response = result["messages"][-1].content

            # Try to parse the output as JSON
            parser = JsonOutputParser()
            try:
                sub_ideas = parser.invoke(response)
            except Exception:
                # Fallback string parsing
                cleaned_response = response.strip()
                if cleaned_response.startswith("```json"):
                    cleaned_response = cleaned_response[7:-3].strip()
                elif cleaned_response.startswith("```"):
                    cleaned_response = cleaned_response[3:-3].strip()

                sub_ideas = json.loads(cleaned_response)

            if not isinstance(sub_ideas, list):
                sub_ideas = [str(response)]
        except Exception as e:
            # Fallback if parsing fails or agent fails
            sub_ideas = [f"Failed to generate sub-idea: {str(e)}"]

        # Ensure we have the right number of branches
        sub_ideas = sub_ideas[:branches]

        children = []
        for idea in sub_ideas:
            child_node = {
                "idea": idea,
                "sub_ideas": expand_node(idea, current_depth + 1)
            }
            children.append(child_node)

        return children

    # 4. Start the initial expansion
    initial_prompt = "Initial analysis of the repository to find general areas of improvement."
    tree = expand_node(initial_prompt, 0)

    return tree
