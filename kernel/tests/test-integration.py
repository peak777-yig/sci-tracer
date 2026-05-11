import unittest
from unittest.mock import patch, MagicMock, AsyncMock
import asyncio
import json
from src.brain import app
from src.schemas import AgentState, Paper, CitationDecision

class TestKernelIntegration(unittest.IsolatedAsyncioTestCase):
    """
    Integration tests for the LangGraph research kernel.
    Mocks external APIs to verify the state machine's logic.
    """

    @patch('src.tools.requests.get')
    @patch('src.brain.eval_agent.run')
    @patch('src.brain.summary_agent.run')
    async def test_full_lineage_flow(self, mock_summary_run, mock_eval_run, mock_oa_get):
        # 1. Mock OpenAlex Search (Self-RAG)
        mock_response_search = MagicMock()
        mock_response_search.status_code = 200
        mock_response_search.json.return_value = {
            "results": [{
                "id": "https://openalex.org/W4395959277",
                "paper_id": "W4395959277",
                "title": "Self-RAG: Learning to Retrieve, Generate, and Critique",
                "publication_year": 2023,
                "cited_by_count": 100,
                "abstract": "We introduce Self-RAG.",
                "authorships": [{"author": {"display_name": "Test Author"}}],
                "host_venue": {"display_name": "Test Venue"}
            }]
        }

        # 2. Mock OpenAlex Paper Detail (for references)
        mock_response_paper = MagicMock()
        mock_response_paper.status_code = 200
        mock_response_paper.json.return_value = {
            "id": "https://openalex.org/W4395959277",
            "referenced_works": ["https://openalex.org/W2167038704"]
        }

        # 3. Mock OpenAlex Reference Detail (RAG-2020)
        mock_response_ref = MagicMock()
        mock_response_ref.status_code = 200
        mock_response_ref.json.return_value = {
            "id": "https://openalex.org/W2167038704",
            "paper_id": "W2167038704",
            "title": "Retrieval-Augmented Generation for Knowledge-Intensive Tasks",
            "publication_year": 2020,
            "cited_by_count": 500,
            "abstract": "We present RAG.",
            "authorships": [{"author": {"display_name": "Test Author"}}],
            "host_venue": {"display_name": "Test Venue"}
        }

        mock_oa_get.side_effect = [mock_response_search, mock_response_paper, mock_response_ref]

        # 4. Mock LLM Citation Decision (Picking RAG-2020)
        # We need a real CitationDecision object for Pydantic validation
        mock_decision = CitationDecision(
            selected_paper_id="W2167038704",
            reasoning_trace="RAG is the direct ancestor.",
            is_foundational=True,
            confidence=1.0
        )

        mock_eval_result = MagicMock()
        mock_eval_result.output = mock_decision
        mock_eval_run.return_value = mock_eval_result

        # 5. Mock Summary Agent
        mock_summary_result = MagicMock()
        mock_summary_result.output = "Summary of the research journey."
        mock_summary_run.return_value = mock_summary_result

        initial_state = AgentState(
            target_topic="Self-RAG",
            trace_id="test-trace",
            max_depth=2,
            depth=0,
            history=[],
            found_root=False
        )

        # Execute the graph
        final_state = await app.ainvoke(initial_state)

        # Assertions
        self.assertEqual(final_state['depth'], 1)
        self.assertEqual(len(final_state['history']), 1)
        self.assertEqual(final_state['history'][0].parent_paper.paper_id, "W2167038704")
        self.assertTrue(final_state['found_root'])
        self.assertIsNotNone(final_state['final_summary'])

        print("✅ Kernel Integration flow passed.")

if __name__ == '__main__':
    unittest.main()
