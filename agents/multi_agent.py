import json
import glob
import requests
import os
import sys

class RetrieverAgent:
    def __init__(self, data_folder):
        self.data = []
        print(f"[Retriever] Loading data from {data_folder}...")
        # Recursively load all JSONs
        files = glob.glob(f"{data_folder}/**/*.json", recursive=True)
        if not files:
            print(f"[Retriever] WARNING: No JSON files found in {data_folder}")
            
        for f in files:
            try:
                with open(f, 'r') as file:
                    raw = json.load(file)
                    # Check for 'stats' in response -> stats
                    if isinstance(raw, dict) and "response" in raw:
                        if "stats" in raw["response"]:
                            self.data.extend(raw["response"]["stats"])
            except Exception as e:
                pass
        print(f"[Retriever] Loaded {len(self.data)} stats entries.")

    def search(self, query):
        # Keyword search (Simple RAG)
        query = query.lower()
        results = []
        
        # We look for matches in player names or teams
        for item in self.data:
            player = item.get("player", {}).get("title", "").lower()
            team = item.get("team", {}).get("title", "").lower()
            
            # If the query mentions this player/team, add the stat to context
            if (player and player in query) or (team and team in query):
                # Clean up the JSON string for the LLM
                results.append(str(item))
        
        # Return top 3 results to fit in context
        return "\n".join(results[:3])

class AnalystAgent:
    def __init__(self, api_url="http://127.0.0.1:8000/infer"):
        self.api_url = api_url

    def ask(self, query, context):
        if not context:
            prompt = query
        else:
            # The RAG Prompt
            prompt = f"Context: {context}\n\nQuestion: {query}\nAnswer:"
        
        try:
            # Send to your FastAPI service
            response = requests.post(self.api_url, json={"prompt": prompt})
            if response.status_code == 200:
                return response.json()["answer"]
            else:
                return f"Error {response.status_code}: {response.text}"
        except Exception as e:
            return f"API Connection Failed: {str(e)}"

if __name__ == "__main__":
    # 1. Setup paths
    # We assume 'data' is one level up from 'agents' folder
    base_path = os.path.dirname(os.path.abspath(__file__))
    data_path = os.path.join(base_path, "../data")
    
    # 2. Init Agents
    retriever = RetrieverAgent(data_path)
    analyst = AnalystAgent()

    # 3. Define the Question
    user_query = "How many runs did Shubman Gill score?"
    print(f"\nUser: {user_query}")
    
    # 4. Retrieve Context (Hard Facts)
    context = retriever.search(user_query)
    print(f"\n[Retriever] Found {len(context)} chars of context.")
    
    # 5. Ask LLM (Soft Reasoning)
    print(f"[Analyst] Asking LLM...")
    answer = analyst.ask(user_query, context)
    print(f"\n[Result]: {answer}")