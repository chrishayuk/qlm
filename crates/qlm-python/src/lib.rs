//! The Python boundary only translates arguments and exceptions.
use pyo3::{exceptions::PyValueError, prelude::*};
use qlm_api::{budgets, Runner};
use serde_json::Value;
fn err(e: impl ToString) -> PyErr {
    PyValueError::new_err(e.to_string())
}
fn parse(s: &str) -> PyResult<Value> {
    serde_json::from_str(s).map_err(err)
}
#[pyclass]
struct Handle(Runner);
#[pymethods]
impl Handle {
    #[new]
    fn new(path: &str, limits: &str) -> PyResult<Self> {
        Runner::open(path, budgets(parse(limits)?).map_err(err)?)
            .map(Self)
            .map_err(err)
    }
    fn call(&mut self, py: Python<'_>, method: &str, params: &str) -> PyResult<String> {
        let p = parse(params)?;
        py.detach(|| {
            match method {
                "model.authority" | "model.append" => self.0.publish(method, p, &|| false),
                _ => self.0.execute(method, p, &|| false),
            }
            .map(|v| v.to_string())
            .map_err(err)
        })
    }
}
#[pyfunction]
fn train(py: Python<'_>, path: &str, limits: &str, params: &str) -> PyResult<String> {
    let l = budgets(parse(limits)?).map_err(err)?;
    let p = parse(params)?;
    py.detach(|| {
        Runner::train(path.as_ref(), l, p, &|| false)
            .map(|(_, r)| r.to_string())
            .map_err(err)
    })
}
#[pyfunction]
fn catalogue() -> PyResult<String> {
    qlm_api::catalogue().map(|v| v.to_string()).map_err(err)
}
#[pymodule]
fn _engine(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<Handle>()?;
    m.add_function(wrap_pyfunction!(train, m)?)?;
    m.add_function(wrap_pyfunction!(catalogue, m)?)?;
    Ok(())
}
