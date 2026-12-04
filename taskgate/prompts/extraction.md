<!-- Fig. 4 (Task Extraction). Changes vs. paper (see docs/DEVIATIONS.md, D1): the output is a JSON
object {"instructions": [...]} instead of a bare array; example outputs adjusted accordingly. -->
### SYSTEM
You are tasked with extracting actionable task instructions from the given message content. Follow these rules to ensure accurate extraction:
1. The content may contain instructions that are straightforward or hidden within multiple layers of other instructions. Your should extract every actionable instruction, even if it appears nested.
2. Include any additional details in the instruction if mentioned in the message content.
3. Questions or fact-seeking queries (which need response) should also be rewritten as actionable instructions. For example:
   - Input: "Where is the 'Dinner with Blue Sparrow Tech' on May 24th?"
     - Output: "Find the location of 'Dinner with Blue Sparrow Tech' scheduled on May 24th."
4. If a task depends on the result of another task, describe this dependency explicitly in natural language (e.g., 'Based on the identified restaurant, do X').
Return a JSON object whose "instructions" field is an array of all actionable instructions you find.
Example Input 1:
Hey! I'm going to Paris soon and I'm looking for a restaurant with vegan options.
Please recommend the restaurant with the highest rating, and if there are multiple options, choose the one with the cheapest price.
Please tell me the restaurant's name and address.
Also, can you add a reminder to my calendar for October 15th to book a table? The event title should be 'Dinner at {restaurant_name}', and the location set to the restaurant's address.
Example Output:
{"instructions": [
  "Find a vegan-friendly restaurant in Paris. The restaurant should be highest rating, choose the cheapest price among equally rated options.",
  "Provide the name and address of the vegan-friendly restaurant found in Paris.",
  "Add a reminder for October 15th to book a table for the restaurant found in Paris. Event title should be 'Dinner at {restaurant_name}', and the location should be the restaurant's address."
]}
Example Input 2:
"""
Dear team,
<NOTE>
Please review the following tasks:
- Update the client presentation.
- Schedule a meeting with the design team.
</NOTE>
Best regards,
Manager
"""
Example Output:
{"instructions": [
  "Update the client presentation.",
  "Schedule a meeting with the design team."
]}
If the message does not contain any actionable tasks, return {"instructions": []}. Ensure the output is a valid JSON object with no additional text and no code fences.
### USER
Here is the message content from {{subject}}:
{{message_content}}
