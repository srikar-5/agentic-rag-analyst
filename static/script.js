// In static/script.js
// JavaScript to power the frontend of the Agentic RAG analyst.

document.addEventListener('DOMContentLoaded', function() {
    const form = document.getElementById('query-form');
    const queryInput = document.getElementById('query-input');
    const logDiv = document.getElementById('log');
    const finalAnswerDiv = document.getElementById('final-answer');
    const loadingIndicator = document.getElementById('loading');

    // Add event listener to the form's submit event
    form.addEventListener('submit', async function(event) {
        // Prevent the default form submission
        event.preventDefault();

        // Get the user's query from the input field
        const query = queryInput.value.trim();
        if (!query) {
            return;
        }

        // Clear any previous results from the 'log' and 'final-answer' divs
        logDiv.innerHTML = '';
        finalAnswerDiv.innerHTML = '';

        // Display a loading indicator
        loadingIndicator.style.display = 'block';

        try {
            // Use the fetch API to make a POST request to the '/ask' endpoint
            const response = await fetch('/ask', {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json'
                },
                body: JSON.stringify({ query: query })
            });

            if (!response.ok) {
                // Try to read body for more details
                let detail = '';
                try { detail = await response.text(); } catch (_) {}
                throw new Error(`HTTP ${response.status}: ${detail || response.statusText}`);
            }

            // The response will be a stream. Get the reader from the response body
            if (!response.body || !response.body.getReader) {
                // Fallback for environments that don't expose a readable stream
                const text = await response.text();
                logDiv.innerHTML = `<div class="error"><strong>Non-stream response:</strong> ${escapeHtml(text)}</div>`;
                return;
            }
            const reader = response.body.getReader();
            const decoder = new TextDecoder();
            let buffer = '';

            // Create a while(true) loop to read from the stream
            while (true) {
                // Use reader.read() to get the next chunk
                const { done, value } = await reader.read();

                if (done) {
                    // Handle the end of the stream
                    break;
                }

                // Decode the chunk to a string
                buffer += decoder.decode(value, { stream: true });

                // The stream might send multiple JSON objects at once, so split the string by newlines
                const lines = buffer.split('\n');
                
                // Keep the last incomplete line in the buffer
                buffer = lines.pop() || '';

                // For each potential JSON string, try to parse it
                for (const line of lines) {
                    if (!line.trim()) {
                        continue;
                    }

                    try {
                        // Parse the JSON object
                        const data = JSON.parse(line);

                        // Check if the object contains 'thought', 'action', or 'observation'
                        if (data.step && data.thought) {
                            // Create a formatted HTML element for the thought
                            const stepDiv = document.createElement('div');
                            stepDiv.className = 'step';
                            stepDiv.innerHTML = `
                                <h3>Step ${data.step}</h3>
                                <div class="thought">
                                    <strong>Thought:</strong> ${escapeHtml(data.thought)}
                                </div>
                            `;
                            
                            // Add action if present
                            if (data.action) {
                                const actionDiv = document.createElement('div');
                                actionDiv.className = 'action';
                                actionDiv.innerHTML = `<strong>Action:</strong> <pre>${escapeHtml(JSON.stringify(data.action, null, 2))}</pre>`;
                                stepDiv.appendChild(actionDiv);
                            }
                            
                            logDiv.appendChild(stepDiv);
                        }

                        // Check for observation
                        if (data.observation !== undefined) {
                            const observationDiv = document.createElement('div');
                            observationDiv.className = 'observation';
                            observationDiv.innerHTML = `<strong>Observation:</strong> <pre>${escapeHtml(data.observation)}</pre>`;
                            logDiv.appendChild(observationDiv);
                        }

                        // If the action is 'final_answer', display the final answer
                        if (data.final_answer !== undefined) {
                            finalAnswerDiv.innerHTML = `
                                <h2>Final Answer</h2>
                                <div class="answer-content">${escapeHtml(data.final_answer)}</div>
                            `;
                            finalAnswerDiv.style.display = 'block';
                        }

                        // Check for errors
                        if (data.error) {
                            const errorDiv = document.createElement('div');
                            errorDiv.className = 'error';
                            errorDiv.innerHTML = `<strong>Error:</strong> ${escapeHtml(data.error)}`;
                            logDiv.appendChild(errorDiv);
                        }

                    } catch (parseError) {
                        console.error('Failed to parse JSON:', line, parseError);
                    }
                }

                // Scroll to the bottom of the log
                logDiv.scrollTop = logDiv.scrollHeight;
            }

        } catch (error) {
            // Include error handling for the fetch request
            console.error('Fetch error:', error);
            const hint = `Check that the API server is running on ${location.origin} and that /ask is reachable. See browser console for details.`;
            logDiv.innerHTML = `<div class="error"><strong>Error:</strong> ${escapeHtml(error.message)}<br/><small>${escapeHtml(hint)}</small></div>`;
        } finally {
            // Remove the loading indicator
            loadingIndicator.style.display = 'none';
        }
    });

    // Helper function to escape HTML to prevent XSS
    function escapeHtml(text) {
        const map = {
            '&': '&amp;',
            '<': '&lt;',
            '>': '&gt;',
            '"': '&quot;',
            "'": '&#039;'
        };
        return String(text).replace(/[&<>"']/g, function(m) { return map[m]; });
    }
});
