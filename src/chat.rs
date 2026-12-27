//! Splits Glimmer chat output into the answer and the private reasoning.
//!
//! The model writes one or more messages, each as a header naming a recipient,
//! `<|message|>`, the body, and then `<|eom|>` or `<|eot|>`:
//!
//! ` to=self<|message|>reasoning<|eom|><|start|>assistant to=user<|message|>answer<|eot|>`

/// Where a piece of generated text belongs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Channel {
    /// Shown to the user (`to=user`, `to=commentary`).
    Answer,
    /// Private reasoning (`to=self`).
    Thinking,
}

/// Token-by-token filter. Starts inside a message header, because the prompt
/// ends with `<|start|>assistant`.
#[derive(Default)]
pub struct ChatFilter {
    header: Vec<u8>,
    body: Option<Channel>,
}

impl ChatFilter {
    /// Feed the decoded bytes of one token. Returns the text to show, if any.
    /// Control tokens and message headers return `None`.
    pub fn push(&mut self, token: &[u8]) -> Option<(Channel, Vec<u8>)> {
        match token {
            b"<|start|>" | b"<|eom|>" | b"<|eot|>" => {
                self.header.clear();
                self.body = None;
                None
            }
            b"<|message|>" => {
                let header = String::from_utf8_lossy(&self.header);
                let thinking = header.split_whitespace().any(|word| word == "to=self");
                self.body = Some(if thinking { Channel::Thinking } else { Channel::Answer });
                self.header.clear();
                None
            }
            _ => match self.body {
                Some(channel) => Some((channel, token.to_vec())),
                None => {
                    self.header.extend_from_slice(token);
                    None
                }
            },
        }
    }

    /// Text left in an unfinished header. Non-empty only if the model did not
    /// follow the message format; show it rather than lose it.
    pub fn finish(&mut self) -> Vec<u8> {
        let rest = std::mem::take(&mut self.header);
        let text = String::from_utf8_lossy(&rest);
        let text = text.trim();
        // A header cut off by the token limit is not an answer.
        if text.is_empty() || text.starts_with("to=") || text.starts_with("assistant") {
            Vec::new()
        } else {
            rest
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run(tokens: &[&str]) -> (String, String) {
        let mut f = ChatFilter::default();
        let (mut answer, mut thinking) = (Vec::new(), Vec::new());
        for t in tokens {
            match f.push(t.as_bytes()) {
                Some((Channel::Answer, b)) => answer.extend(b),
                Some((Channel::Thinking, b)) => thinking.extend(b),
                None => {}
            }
        }
        answer.extend(f.finish());
        (String::from_utf8(answer).unwrap(), String::from_utf8(thinking).unwrap())
    }

    #[test]
    fn splits_reasoning_from_answer() {
        let (answer, thinking) = run(&[
            " to", "=self", "<|message|>", "17*23", " = 391", "<|eom|>", "<|start|>", "assistant",
            " to", "=user", "<|message|>", "391", "<|eot|>",
        ]);
        assert_eq!(answer, "391");
        assert_eq!(thinking, "17*23 = 391");
    }

    #[test]
    fn commentary_is_visible() {
        let (answer, _) = run(&[" to=commentary", "<|message|>", "Checking.", "<|eom|>"]);
        assert_eq!(answer, "Checking.");
    }

    #[test]
    fn unformatted_output_is_not_lost() {
        assert_eq!(run(&["Hello", " there"]).0, "Hello there");
    }

    #[test]
    fn cut_off_header_is_not_an_answer() {
        assert_eq!(run(&[" to=self", "<|message|>", "hmm", "<|eom|>", "<|start|>", "assistant", " to"]).0, "");
    }
}
