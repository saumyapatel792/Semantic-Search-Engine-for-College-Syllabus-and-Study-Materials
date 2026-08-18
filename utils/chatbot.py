"""
utils/chatbot.py
Conversational RAG Chatbot — manages context retrieval, prompt formatting, chat history,
and interfaces with Hugging Face Serverless Inference API or OpenAI API.
"""

import os
import requests
import json
from typing import List, Dict, Tuple
from utils.searcher import HybridSearchEngine

class CurriculumChatbot:
    """Manages conversational retrieval-augmented generation (RAG) session."""

    def __init__(self, hybrid_engine: HybridSearchEngine):
        self.engine = hybrid_engine
        self.history: List[Dict[str, str]] = []

    def clear_history(self):
        self.history = []

    def get_history_as_text(self) -> str:
        text = ""
        for turn in self.history[-5:]: # Keep last 5 turns to stay within context windows
            role = "Student" if turn["role"] == "user" else "Assistant"
            text += f"{role}: {turn['content']}\n"
        return text

    def generate_response(
        self,
        query: str,
        openai_key: str = "",
        hf_token: str = "",
        model_name: str = "HuggingFaceH4/zephyr-7b-beta",
        top_k: int = 3
    ) -> Tuple[str, List[dict]]:
        """
        Retrieves relevant passages, formats prompt, calls LLM, and updates chat history.
        Returns (llm_response, source_passages).
        """
        # 1. Retrieve Context
        results, _ = self.engine.search(query, top_k=top_k)
        
        # 2. Format Context and Sources
        context_str = ""
        sources = []
        for r in results:
            context_str += f"- [{r.title} ({r.reference})]: \"{r.text}\"\n\n"
            sources.append({
                "title": r.title,
                "reference": r.reference,
                "text": r.text,
                "doc_type": r.doc_type,
                "score": r.score,
                "file_path": r.file_path,
                "url": r.url
            })

        history_str = self.get_history_as_text()

        # 3. Choose Generator and Call API
        llm_response = ""
        
        if openai_key:
            llm_response = self._call_openai(query, context_str, history_str, openai_key)
        else:
            # Default to Hugging Face Inference API
            # If token is empty, we attempt unauthenticated call (subject to rate limit)
            llm_response = self._call_huggingface(query, context_str, history_str, model_name, hf_token)

        # Fallback if API calls fail or are empty
        if not llm_response:
            llm_response = self._generate_local_fallback(query, results)

        # 4. Update History
        self.history.append({"role": "user", "content": query})
        self.history.append({"role": "assistant", "content": llm_response})

        return llm_response, sources

    def _call_openai(self, query: str, context: str, history: str, api_key: str) -> str:
        url = "https://api.openai.com/v1/chat/completions"
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}"
        }
        
        system_prompt = (
            "You are a helpful, brilliant teaching assistant for a college course.\n"
            "Answer the student's question accurately using the provided course context and chat history.\n"
            "Always cite the source documents (e.g. '[MSC_BNN vs ANN.pptx (Slide 5)]') in your response where relevant.\n"
            "If the answer is not present in the context, formulate a general academic explanation, but explicitly state that it is not in the course curriculum."
        )
        
        prompt = f"Retrieved Context:\n{context}\n\nChat History:\n{history}\n\nStudent's Question: {query}\n"
        
        data = {
            "model": "gpt-4o-mini",
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": prompt}
            ],
            "temperature": 0.4
        }
        
        try:
            response = requests.post(url, headers=headers, json=data, timeout=15)
            if response.status_code == 200:
                return response.json()["choices"][0]["message"]["content"].strip()
            else:
                print(f"OpenAI API Error: {response.text}")
        except Exception as e:
            print(f"OpenAI Call Exception: {e}")
        return ""

    def _call_huggingface(self, query: str, context: str, history: str, model_name: str, token: str) -> str:
        url = f"https://api-inference.huggingface.co/models/{model_name}"
        headers = {}
        if token:
            headers["Authorization"] = f"Bearer {token}"
            
        system_prompt = (
            "You are a helpful academic teaching assistant for college courses. "
            "Using the following retrieved syllabus, lecture slides, and notes passages, answer the student's question. "
            "Use clear bullet points and formatting. Cite the source files (like '[MSC_BNN vs ANN.pptx (Slide 5)]') in your response. "
            "If not in the context, provide a general definition but state it is not in the course syllabus."
        )
        
        full_prompt = (
            f"<system>\n{system_prompt}</s>\n"
            f"<user>\nRetrieved Context:\n{context}\n\nChat History:\n{history}\n\nStudent's Question: {query}</s>\n"
            f"<assistant>\n"
        )
        
        data = {
            "inputs": full_prompt,
            "parameters": {
                "max_new_tokens": 512,
                "temperature": 0.3,
                "return_full_text": False
            }
        }
        
        try:
            response = requests.post(url, headers=headers, json=data, timeout=20)
            if response.status_code == 200:
                res_json = response.json()
                if isinstance(res_json, list) and len(res_json) > 0:
                    output_text = res_json[0].get("generated_text", "")
                    # Clean up assistant token if model repeated it
                    if "<assistant>" in output_text:
                        output_text = output_text.split("<assistant>")[-1]
                    return output_text.strip()
            else:
                print(f"HuggingFace API Error {response.status_code}: {response.text}")
        except Exception as e:
            print(f"HuggingFace Call Exception: {e}")
        return ""

    def _generate_local_fallback(self, query: str, results: List) -> str:
        """Fully local template-based response using retrieved snippets if APIs fail."""
        if not results:
            return "I'm sorry, I couldn't find any relevant materials in your syllabus or notes for this question."
            
        primary = results[0]
        response = (
            f" **Curriculum Search Result (Local Offline Mode)**\n\n"
            f"Based on **{primary.title}** ({primary.reference}), here is the most relevant snippet:\n\n"
            f"> \"{primary.text}\"\n\n"
        )
        
        if len(results) > 1:
            response += "Other potentially helpful materials include:\n"
            for r in results[1:3]:
                response += f"- **{r.title}** ({r.reference}): *\"{r.text[:120]}...\"*\n"
                
        response += "\n*(Note: Cloud LLM services are currently offline or unconfigured. This is a local keyword-semantic retrieval fallback.)*"
        return response
