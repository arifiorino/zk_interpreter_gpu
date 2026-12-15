//! Parser for the protocol language. Lambda bodies stay as syntax trees and are
//! evaluated by the protocol runtime; protocol files never execute host code.

#[derive(Clone, Debug, PartialEq)]
pub enum Expr {
    Int(u64),
    String(String),
    Name(String),
    List(Vec<Expr>),
    Call(String, Vec<Expr>),
    Attribute(Box<Expr>, String),
    Unary(UnaryOp, Box<Expr>),
    Binary(BinaryOp, Box<Expr>, Box<Expr>),
    Compare(Vec<Expr>, Vec<CompareOp>),
    Lambda(Vec<String>, Box<Expr>),
}

impl Expr {
    /// Whether the expression mentions `name`; lambdas are treated as capturing it.
    pub fn uses(&self, name: &str) -> bool {
        match self {
            Self::Name(n) => n == name,
            Self::Unary(_, value) | Self::Attribute(value, _) => value.uses(name),
            Self::Binary(_, a, b) => a.uses(name) || b.uses(name),
            Self::Call(_, args) | Self::List(args) | Self::Compare(args, _) => {
                args.iter().any(|arg| arg.uses(name))
            }
            Self::Lambda(_, _) => true,
            Self::Int(_) | Self::String(_) => false,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UnaryOp {
    Neg,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BinaryOp {
    Add,
    Sub,
    Mul,
    Shl,
    And,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CompareOp {
    Lt,
    Le,
    Gt,
    Ge,
    Eq,
    Ne,
}

#[derive(Clone, Debug, PartialEq)]
pub enum Instruction {
    Prover {
        name: String,
        value: Expr,
    },
    Verifier {
        name: String,
        value: Expr,
    },
    Assert(Expr),
    Challenge {
        name: String,
        dimensions: Option<Expr>,
    },
    Commit {
        commitment: String,
        polynomial: String,
    },
    Open {
        commitment: String,
        point: Expr,
        destination: String,
    },
    Sumcheck {
        sum: Expr,
        claims: Vec<String>,
        lambda: Expr,
    },
    FractionalSumcheck {
        claims: Vec<String>,
        dimensions: Vec<Expr>,
        numerators: Vec<Expr>,
        denominators: Vec<Expr>,
    },
}

#[derive(Clone, Debug, PartialEq)]
enum Token {
    Int(u64),
    String(String),
    Name(String),
    Plus,
    Minus,
    Star,
    Shl,
    Caret,
    Equals,
    Sample,
    Comparison(CompareOp),
    LeftParen,
    RightParen,
    LeftBracket,
    RightBracket,
    Comma,
    Colon,
    Dot,
}

#[derive(Clone, Debug)]
struct Lexeme {
    token: Token,
    column: usize,
}

fn lex(source: &str) -> Result<Vec<Lexeme>, String> {
    let mut chars = source.char_indices().peekable();
    let mut tokens = Vec::new();
    while let Some((offset, ch)) = chars.next() {
        if ch.is_whitespace() {
            continue;
        }
        if ch == '#' {
            break;
        }
        let column = source[..offset].chars().count() + 1;
        let token = match ch {
            '0'..='9' => {
                let mut text = String::from(ch);
                while let Some(&(_, next)) = chars.peek() {
                    if !next.is_ascii_digit() {
                        break;
                    }
                    chars.next();
                    text.push(next);
                }
                Token::Int(
                    text.parse()
                        .map_err(|_| format!("column {column}: integer exceeds the u64 range"))?,
                )
            }
            'a'..='z' | 'A'..='Z' | '_' => {
                let mut name = String::from(ch);
                while let Some(&(_, next)) = chars.peek() {
                    if !(next.is_ascii_alphanumeric() || next == '_') {
                        break;
                    }
                    chars.next();
                    name.push(next);
                }
                Token::Name(name)
            }
            '\"' | '\'' => {
                let quote = ch;
                let mut text = String::new();
                let mut closed = false;
                while let Some((_, next)) = chars.next() {
                    if next == quote {
                        closed = true;
                        break;
                    }
                    if next == '\\' {
                        let (_, escape) = chars.next().ok_or_else(|| {
                            format!("column {column}: unterminated string escape")
                        })?;
                        text.push(match escape {
                            'n' => '\n',
                            'r' => '\r',
                            't' => '\t',
                            '\\' => '\\',
                            '\"' => '\"',
                            '\'' => '\'',
                            _ => {
                                return Err(format!(
                                    "column {column}: unsupported string escape \\{escape}"
                                ));
                            }
                        });
                    } else {
                        text.push(next);
                    }
                }
                if !closed {
                    return Err(format!("column {column}: unterminated string"));
                }
                Token::String(text)
            }
            '+' => Token::Plus,
            '-' => Token::Minus,
            '*' => Token::Star,
            '^' => Token::Caret,
            '(' => Token::LeftParen,
            ')' => Token::RightParen,
            '[' => Token::LeftBracket,
            ']' => Token::RightBracket,
            ',' => Token::Comma,
            ':' => Token::Colon,
            '.' => Token::Dot,
            '=' => {
                if matches!(chars.peek(), Some((_, '='))) {
                    chars.next();
                    Token::Comparison(CompareOp::Eq)
                } else {
                    Token::Equals
                }
            }
            '<' | '>' => {
                if ch == '<' && matches!(chars.peek(), Some((_, '<'))) {
                    chars.next();
                    tokens.push(Lexeme {
                        token: Token::Shl,
                        column,
                    });
                    continue;
                }
                let inclusive = matches!(chars.peek(), Some((_, '=')));
                if inclusive {
                    chars.next();
                }
                Token::Comparison(match (ch, inclusive) {
                    ('<', false) => CompareOp::Lt,
                    ('<', true) => CompareOp::Le,
                    ('>', false) => CompareOp::Gt,
                    ('>', true) => CompareOp::Ge,
                    _ => unreachable!(),
                })
            }
            '!' => {
                if !matches!(chars.peek(), Some((_, '='))) {
                    return Err(format!("column {column}: expected !="));
                }
                chars.next();
                Token::Comparison(CompareOp::Ne)
            }
            '$' => {
                if !matches!(chars.peek(), Some((_, '='))) {
                    return Err(format!("column {column}: expected $="));
                }
                chars.next();
                Token::Sample
            }
            _ => return Err(format!("column {column}: unsupported character {ch:?}")),
        };
        tokens.push(Lexeme { token, column });
    }
    Ok(tokens)
}

struct Parser {
    tokens: Vec<Lexeme>,
    index: usize,
    end_column: usize,
}

impl Parser {
    fn new(source: &str) -> Result<Self, String> {
        Ok(Self {
            tokens: lex(source)?,
            index: 0,
            end_column: source.chars().count() + 1,
        })
    }

    fn peek(&self) -> Option<&Token> {
        self.tokens.get(self.index).map(|lexeme| &lexeme.token)
    }

    fn error(&self, message: impl std::fmt::Display) -> String {
        let column = self
            .tokens
            .get(self.index)
            .map_or(self.end_column, |lexeme| lexeme.column);
        format!("column {column}: {message}")
    }

    fn consume(&mut self, token: &Token) -> bool {
        if self.peek() == Some(token) {
            self.index += 1;
            true
        } else {
            false
        }
    }

    fn expect(&mut self, token: Token) -> Result<(), String> {
        if self.consume(&token) {
            Ok(())
        } else {
            Err(self.error(format!("expected {token:?}, found {:?}", self.peek())))
        }
    }

    fn is_name(&self, expected: &str) -> bool {
        matches!(self.peek(), Some(Token::Name(name)) if name == expected)
    }

    fn name(&mut self) -> Result<String, String> {
        match self.peek() {
            Some(Token::Name(name)) if !matches!(name.as_str(), "lambda" | "and") => {
                let name = name.clone();
                self.index += 1;
                Ok(name)
            }
            _ => Err(self.error("expected an identifier")),
        }
    }

    fn finish(&self) -> Result<(), String> {
        if self.peek().is_some() {
            Err(self.error(format!("unexpected trailing token {:?}", self.peek())))
        } else {
            Ok(())
        }
    }

    fn expression(&mut self) -> Result<Expr, String> {
        if self.is_name("lambda") {
            self.index += 1;
            let mut parameters = vec![self.name()?];
            while self.consume(&Token::Comma) {
                let parameter = self.name()?;
                if parameters.contains(&parameter) {
                    return Err(self.error(format!("duplicate lambda parameter {parameter}")));
                }
                parameters.push(parameter);
            }
            self.expect(Token::Colon)?;
            return Ok(Expr::Lambda(parameters, Box::new(self.expression()?)));
        }
        self.and()
    }

    fn and(&mut self) -> Result<Expr, String> {
        let mut left = self.comparison()?;
        while self.is_name("and") {
            self.index += 1;
            left = Expr::Binary(BinaryOp::And, Box::new(left), Box::new(self.comparison()?));
        }
        Ok(left)
    }

    fn comparison(&mut self) -> Result<Expr, String> {
        let first = self.shift()?;
        if !matches!(self.peek(), Some(Token::Comparison(_))) {
            return Ok(first);
        }
        let mut operands = vec![first];
        let mut operators = Vec::new();
        while let Some(Token::Comparison(op)) = self.peek() {
            operators.push(*op);
            self.index += 1;
            operands.push(self.shift()?);
        }
        Ok(Expr::Compare(operands, operators))
    }

    fn shift(&mut self) -> Result<Expr, String> {
        let mut left = self.additive()?;
        while self.consume(&Token::Shl) {
            left = Expr::Binary(BinaryOp::Shl, Box::new(left), Box::new(self.additive()?));
        }
        Ok(left)
    }

    fn additive(&mut self) -> Result<Expr, String> {
        let mut left = self.product()?;
        loop {
            let op = match self.peek() {
                Some(Token::Plus) => BinaryOp::Add,
                Some(Token::Minus) => BinaryOp::Sub,
                _ => break,
            };
            self.index += 1;
            left = Expr::Binary(op, Box::new(left), Box::new(self.product()?));
        }
        Ok(left)
    }

    fn product(&mut self) -> Result<Expr, String> {
        let mut left = self.unary()?;
        while self.consume(&Token::Star) {
            left = Expr::Binary(BinaryOp::Mul, Box::new(left), Box::new(self.unary()?));
        }
        Ok(left)
    }

    fn unary(&mut self) -> Result<Expr, String> {
        if self.consume(&Token::Minus) {
            Ok(Expr::Unary(UnaryOp::Neg, Box::new(self.unary()?)))
        } else {
            self.postfix()
        }
    }

    fn postfix(&mut self) -> Result<Expr, String> {
        let mut value = self.atom()?;
        loop {
            if self.consume(&Token::Dot) {
                value = Expr::Attribute(Box::new(value), self.name()?);
            } else if self.consume(&Token::LeftParen) {
                let Expr::Name(name) = value else {
                    return Err(self.error("only named functions and polynomials can be called"));
                };
                value = Expr::Call(name, self.items(Token::RightParen)?);
            } else {
                break;
            }
        }
        Ok(value)
    }

    fn atom(&mut self) -> Result<Expr, String> {
        match self.peek().cloned() {
            Some(Token::Int(value)) => {
                self.index += 1;
                Ok(Expr::Int(value))
            }
            Some(Token::String(value)) => {
                self.index += 1;
                Ok(Expr::String(value))
            }
            Some(Token::Name(_)) => Ok(Expr::Name(self.name()?)),
            Some(Token::LeftParen) => {
                self.index += 1;
                let value = self.expression()?;
                self.expect(Token::RightParen)?;
                Ok(value)
            }
            Some(Token::LeftBracket) => {
                self.index += 1;
                Ok(Expr::List(self.items(Token::RightBracket)?))
            }
            _ => Err(self.error("expected an expression")),
        }
    }

    fn items(&mut self, close: Token) -> Result<Vec<Expr>, String> {
        let mut items = Vec::new();
        if self.consume(&close) {
            return Ok(items);
        }
        loop {
            items.push(self.expression()?);
            if self.consume(&close) {
                return Ok(items);
            }
            self.expect(Token::Comma)?;
            if self.consume(&close) {
                return Ok(items);
            }
        }
    }

    fn instruction(&mut self) -> Result<Instruction, String> {
        let kind = self.name()?;
        match kind.as_str() {
            "prover" | "verifier" => {
                if kind == "verifier" && self.is_name("assert") {
                    self.index += 1;
                    self.expect(Token::LeftParen)?;
                    let value = self.expression()?;
                    self.expect(Token::RightParen)?;
                    return Ok(Instruction::Assert(value));
                }
                let name = self.name()?;
                if kind == "verifier" && self.consume(&Token::Sample) {
                    if !self.is_name("F") {
                        return Err(self.error("challenges must sample F or F^(dimensions)"));
                    }
                    self.index += 1;
                    let dimensions = if self.consume(&Token::Caret) {
                        Some(self.expression()?)
                    } else {
                        None
                    };
                    return Ok(Instruction::Challenge { name, dimensions });
                }
                self.expect(Token::Equals)?;
                let value = self.expression()?;
                if kind == "prover" {
                    Ok(Instruction::Prover { name, value })
                } else {
                    Ok(Instruction::Verifier { name, value })
                }
            }
            "commit" => Ok(Instruction::Commit {
                commitment: self.name()?,
                polynomial: self.name()?,
            }),
            "open" => {
                let commitment = self.name()?;
                self.expect(Token::LeftParen)?;
                let point = self.expression()?;
                self.expect(Token::RightParen)?;
                self.expect(Token::Equals)?;
                let mut destination = self.name()?;
                while self.consume(&Token::Dot) {
                    destination.push('.');
                    destination.push_str(&self.name()?);
                }
                Ok(Instruction::Open {
                    commitment,
                    point,
                    destination,
                })
            }
            "sumcheck" => {
                let sum = self.expression()?;
                self.expect(Token::LeftBracket)?;
                let mut claims = Vec::new();
                if !self.consume(&Token::RightBracket) {
                    loop {
                        claims.push(self.name()?);
                        if self.consume(&Token::RightBracket) {
                            break;
                        }
                        self.expect(Token::Comma)?;
                        if self.consume(&Token::RightBracket) {
                            break;
                        }
                    }
                }
                let lambda = self.expression()?;
                if !matches!(lambda, Expr::Lambda(_, _)) {
                    return Err(self.error("sumcheck requires a lambda"));
                }
                Ok(Instruction::Sumcheck {
                    sum,
                    claims,
                    lambda,
                })
            }
            "fractional_sumcheck" => {
                let Expr::List(names) = self.expression()? else {
                    return Err(self.error("fractional_sumcheck claims must be a list"));
                };
                let claims = names
                    .into_iter()
                    .map(|name| match name {
                        Expr::Name(name) => Ok(name),
                        _ => Err(self.error("fractional_sumcheck claims must be identifiers")),
                    })
                    .collect::<Result<_, _>>()?;
                let Expr::List(dimensions) = self.expression()? else {
                    return Err(self.error("fractional_sumcheck dimensions must be a list"));
                };
                let Expr::List(numerators) = self.expression()? else {
                    return Err(self.error("fractional_sumcheck numerators must be a list"));
                };
                let Expr::List(denominators) = self.expression()? else {
                    return Err(self.error("fractional_sumcheck denominators must be a list"));
                };
                if dimensions.is_empty()
                    || dimensions.len() != numerators.len()
                    || dimensions.len() != denominators.len()
                    || numerators
                        .iter()
                        .chain(&denominators)
                        .any(|value| !matches!(value, Expr::Lambda(_, _)))
                {
                    return Err(self.error(
                        "fractional_sumcheck needs equally sized dimension and lambda lists",
                    ));
                }
                Ok(Instruction::FractionalSumcheck {
                    claims,
                    dimensions,
                    numerators,
                    denominators,
                })
            }
            _ => Err(self.error(format!("unsupported instruction {kind:?}"))),
        }
    }
}

/// Parse an expression with arithmetic precedence, chained comparisons, and
/// lambdas. Any unconsumed input is an error.
#[allow(dead_code)]
pub fn expression(source: &str) -> Result<Expr, String> {
    let mut parser = Parser::new(source)?;
    let result = parser.expression()?;
    parser.finish()?;
    Ok(result)
}

/// Parse one instruction. Empty lines and comments return `None`; `#` inside a
/// quoted string remains part of that string.
pub fn line(source: &str) -> Result<Option<Instruction>, String> {
    let mut parser = Parser::new(source)?;
    if parser.tokens.is_empty() {
        return Ok(None);
    }
    let result = parser.instruction()?;
    parser.finish()?;
    Ok(Some(result))
}
