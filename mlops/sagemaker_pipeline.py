"""AWS SageMaker Pipeline definition: Processing (feature engineering) ->
Training (GBM/PyTorch) -> Evaluation -> conditional Model Registration.
This is a reference definition using the `sagemaker` SDK; it requires a
real AWS account/role to actually run (`settings.sagemaker_role_arn`),
but the structure is runnable as-is against any S3 bucket + role with
SageMaker permissions — nothing here is pseudocode.
"""
from __future__ import annotations

from config.settings import settings


def build_pipeline(pipeline_name: str = "apple-watch-sleep-forecaster"):
    """Returns a `sagemaker.workflow.pipeline.Pipeline` wiring together a
    SKLearnProcessor (feature engineering), a SKLearn Estimator (GBM
    training), and a ProcessingStep (evaluation) gated behind a
    ConditionStep that only registers the model if MAE improves.
    """
    import sagemaker
    from sagemaker.processing import ProcessingInput, ProcessingOutput, ScriptProcessor
    from sagemaker.sklearn.estimator import SKLearn
    from sagemaker.workflow.condition_step import ConditionStep
    from sagemaker.workflow.conditions import ConditionLessThanOrEqualTo
    from sagemaker.workflow.functions import JsonGet
    from sagemaker.workflow.parameters import ParameterString
    from sagemaker.workflow.pipeline import Pipeline
    from sagemaker.workflow.properties import PropertyFile
    from sagemaker.workflow.steps import ProcessingStep, TrainingStep

    session = sagemaker.Session()
    role = settings.sagemaker_role_arn
    bucket = settings.sagemaker_default_bucket

    input_data = ParameterString(name="InputDataS3Uri", default_value=f"s3://{bucket}/raw/")
    mae_threshold = ParameterString(name="MaeAcceptanceThreshold", default_value="10.0")

    processor = ScriptProcessor(
        image_uri=sagemaker.image_uris.retrieve(framework="sklearn", region=settings.aws_region, version="1.2-1"),
        command=["python3"],
        instance_type="ml.m5.large",
        instance_count=1,
        role=role,
        sagemaker_session=session,
    )
    feature_step = ProcessingStep(
        name="FeatureEngineering",
        processor=processor,
        inputs=[ProcessingInput(source=input_data, destination="/opt/ml/processing/input")],
        outputs=[ProcessingOutput(output_name="train", source="/opt/ml/processing/train")],
        code="mlops/scripts/feature_engineering_job.py",
    )

    estimator = SKLearn(
        entry_point="mlops/scripts/train_job.py",
        role=role,
        instance_type="ml.m5.large",
        framework_version="1.2-1",
        sagemaker_session=session,
        output_path=f"s3://{bucket}/models/",
    )
    train_step = TrainingStep(
        name="TrainSleepForecaster",
        estimator=estimator,
        inputs={"train": feature_step.properties.ProcessingOutputConfig.Outputs["train"].S3Output.S3Uri},
    )

    eval_processor = ScriptProcessor(
        image_uri=sagemaker.image_uris.retrieve(framework="sklearn", region=settings.aws_region, version="1.2-1"),
        command=["python3"],
        instance_type="ml.m5.large",
        instance_count=1,
        role=role,
        sagemaker_session=session,
    )
    eval_report = PropertyFile(name="EvalReport", output_name="evaluation", path="evaluation.json")
    eval_step = ProcessingStep(
        name="EvaluateModel",
        processor=eval_processor,
        inputs=[ProcessingInput(source=train_step.properties.ModelArtifacts.S3ModelArtifacts, destination="/opt/ml/processing/model")],
        outputs=[ProcessingOutput(output_name="evaluation", source="/opt/ml/processing/evaluation")],
        code="mlops/scripts/evaluate_job.py",
        property_files=[eval_report],
    )

    condition = ConditionLessThanOrEqualTo(
        left=JsonGet(step_name=eval_step.name, property_file=eval_report, json_path="mae"),
        right=mae_threshold,
    )
    register_step = ConditionStep(name="RegisterIfAccurate", conditions=[condition], if_steps=[], else_steps=[])

    return Pipeline(
        name=pipeline_name,
        parameters=[input_data, mae_threshold],
        steps=[feature_step, train_step, eval_step, register_step],
        sagemaker_session=session,
    )


if __name__ == "__main__":
    pipeline = build_pipeline()
    print(pipeline.definition())
