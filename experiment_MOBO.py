if __name__ == '__main__':
    import os
    script_dir = os.path.dirname(os.path.abspath(__file__)) 
    import sys
    
    import numpy as np
    import torch
    from botorch.sampling.normal import SobolQMCNormalSampler
    from botorch.optim import optimize_acqf
    from botorch.utils.multi_objective.pareto import is_non_dominated
    from botorch.test_functions.multi_objective import DTLZ2, VehicleSafety,ZDT1
    from bope.problem import VLMOP3,NegativeVehicleSafety,KumaraswamyCDFProduct,AdaptedOSY,CarCabDesign
    from bope.problem import LinearUtility,ExponentialUtility,CobbDouglas,QuadraticUtility,LinearExponential
    from bope.utilis import (get_initial_points,get_corresponding_XY_pairs,
                            generate_new_pair)
    from bope.model import fit_outcome_model,fit_pref_model_GP
    from botorch.acquisition.logei import qLogNoisyExpectedImprovement
    from botorch.acquisition import LearnedObjective
    import random
    import copy
    from bope.variables import NUM_RESTARTS,RAW_SAMPLES,OPTIONS 
    from botorch.utils.sampling import sample_simplex
    from botorch.acquisition.objective import GenericMCObjective
    from botorch.utils.multi_objective.scalarization import get_chebyshev_scalarization
    from botorch.acquisition.monte_carlo import qNoisyExpectedImprovement
    from botorch.optim.optimize import optimize_acqf, optimize_acqf_list
    from botorch.utils.multi_objective.box_decompositions.non_dominated import FastNondominatedPartitioning
    from botorch.acquisition.multi_objective.monte_carlo import qNoisyExpectedHypervolumeImprovement
    
    import warnings
    warnings.filterwarnings("ignore")
    
    torch.set_default_dtype(torch.double)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.double
    
    noise_type = 'no_noise' # we do not care noise in these algorithms
    

    ########################### define the problem #############################################
    problem_information = []

    temp={}
    temp['experiment_name'] = 'ZDT1_10d_LinearExponential' 
    temp['input_dim'] = 10
    temp['output_dim'] = 2
    temp['multioutput_fun'] = ZDT1(dim=temp['input_dim'],num_objectives=temp['output_dim'] ,negate=True) 
    temp['UtilityFunction'] = LinearExponential()  
    temp['exp_num'] = 50
    temp['best_U'] = 67.83067983438613
    problem_information.append(temp)

    temp={}
    temp['experiment_name'] = 'DTLZ2_LinearUtilityLowDimension' 
    temp['input_dim'] = 3
    temp['output_dim'] = 2
    temp['multioutput_fun'] = DTLZ2(dim=temp['input_dim'],num_objectives=temp['output_dim'] ,negate=True) 
    temp['ref'] = temp['multioutput_fun'] .ref_point
    temp['UtilityFunction'] = LinearUtility(theta=torch.tensor([3.5,6.5]))  
    temp['exp_num'] = 30
    temp['best_U'] = -3.5
    problem_information.append(temp)
    
    
    temp={}
    temp['experiment_name'] = 'VLMOP3_ExponentialUtility' 
    temp['input_dim'] = 2
    temp['output_dim'] = 3
    temp['multioutput_fun'] = VLMOP3()
    temp['ref'] = torch.tensor([0.,-80.,0.1])
    temp['UtilityFunction'] = ExponentialUtility(theta=torch.tensor([0.35]))  
    temp['exp_num'] = 50
    temp['best_U'] = -181.1189064775784
    problem_information.append(temp)
    

    temp={}
    temp['experiment_name'] = 'OSY_Quadratic' 
    temp['input_dim'] = 6
    temp['output_dim'] = 8
    temp['multioutput_fun'] = AdaptedOSY(noise_std=0.) 
    temp['ref'] =  torch.tensor([0.0] * 8)
    temp['UtilityFunction'] = QuadraticUtility() 
    temp['exp_num'] = 50
    temp['best_U'] = 305.4552
    problem_information.append(temp)
    


    temp={}
    temp['experiment_name'] = 'VehicleSafety_KumaraswamyCDF'   
    temp['input_dim'] = 5
    temp['output_dim'] = 3
    temp['multioutput_fun'] = NegativeVehicleSafety(noise_std=0.)
    
    temp['ref'] = -temp['multioutput_fun'] .ref_point
    concentration1 = torch.tensor([0.5, 1, 1.5])
    concentration2 = torch.tensor([1.0, 2.0, 3.0])
    Y_bounds = torch.tensor(
                                [
                                    [0, 0, 0],
                                    [1, 1, 1],
                                ]
                            )
    temp['UtilityFunction'] = KumaraswamyCDFProduct(
                                concentration1=concentration1, concentration2=concentration2, Y_bounds=Y_bounds)
    temp['exp_num'] = 50
    temp['best_U'] = 0.898360063231304
    problem_information.append(temp)


    temp={}
    temp['experiment_name'] = 'CarCabDesign' 
    temp['input_dim'] = 7
    temp['output_dim'] = 9
    temp['multioutput_fun'] = CarCabDesign(noise_std=0.)
    temp['ref'] =  torch.tensor([-0.5] * 9)
    temp['UtilityFunction'] = CobbDouglas(theta=torch.tensor([0.75,0.5,0.5,0.3,0.7,0.5,0.65,0.8,0.55])) 
    temp['exp_num'] = 50
    temp['best_U'] =  40.436247758433794
    problem_information.append(temp)
    
    
    
    #########################################################################################
    sampling_policy_name = 'qNParEGO' #'qNEHVI', 'qNParEGO'
    
    sample_num = 32
        
    for information in problem_information:
        
        # read the information
        experiment_name = information['experiment_name'] 
        input_dim = information['input_dim'] 
        output_dim = information['output_dim'] 
        multioutput_fun = information['multioutput_fun']
        UtilityFunction = information['UtilityFunction'] 
        exp_num = information['exp_num'] 
        ref_point = information['ref'] 
        
        print('ref point ',ref_point)
        
        if input_dim<=5:
            NUM_Y_INITIAL = 16
        else:
            NUM_Y_INITIAL = 32
            
            
            
        q_preference = 1
        q_design = 1

           
        if len(sys.argv) > 1:

            experiment_number = int(sys.argv[1])
            print('experiment id: ',experiment_number)
            filename = [experiment_name, sampling_policy_name, str(experiment_number)]
            
            print(filename)
            results_filename = '_'.join(filename)

            random.seed(1234+experiment_number)
            torch.manual_seed(1234+experiment_number)
            
            init_Y_BO_num = NUM_Y_INITIAL
            X_bounds = multioutput_fun.bounds
            X_BO = get_initial_points(X_bounds,init_Y_BO_num,device,dtype,seed=experiment_number)
            Y_BO = multioutput_fun(X_BO)

            utility_record = UtilityFunction(Y_BO)
            print('the best utility is: ',utility_record.max()) #print the initial best utility


            # experiment run
            for iter in range(exp_num):

                print('run index: ',iter)

                random.seed(iter)
                torch.manual_seed(iter)

                # Build the output surrogate model
                output_model = fit_outcome_model(X=X_BO, Y=Y_BO, X_bounds=X_bounds)
                
                
                if sampling_policy_name == 'qNParEGO':
                
                    with torch.no_grad():
                        pred = output_model.posterior(X_BO).mean
                        
                    
                    acq_func_list = []
                    for _ in range(q_design):
                        weights = sample_simplex(output_dim).squeeze()
                        objective = GenericMCObjective(
                            get_chebyshev_scalarization(weights=weights, Y=pred)
                        )
                        
                        sampler = SobolQMCNormalSampler(sample_shape=torch.Size([sample_num]))
                        acq_func = qNoisyExpectedImprovement(  
                            model=output_model,
                            objective=objective,
                            X_baseline=X_BO,
                            sampler=sampler,
                            prune_baseline=True,
                        )
                        acq_func_list.append(acq_func)
                    # optimize
                    X_next, val = optimize_acqf_list(
                        acq_function_list=acq_func_list,
                        bounds=X_bounds,
                        num_restarts=NUM_RESTARTS,
                        raw_samples=RAW_SAMPLES,  # used for intialization heuristic
                        options=OPTIONS)
                
                elif sampling_policy_name == 'qNEHVI':
                   
                    sampler = SobolQMCNormalSampler(sample_shape=torch.Size([sample_num]))
                    
                    acq_func = qNoisyExpectedHypervolumeImprovement(
                        model=output_model,
                        ref_point=ref_point.tolist(),  # use known reference point
                        X_baseline=X_BO,
                        prune_baseline=True,  # prune baseline points that have estimated zero probability of being Pareto optimal
                        sampler=sampler,
                    )
                    # optimize
                    X_next, _ = optimize_acqf(
                        acq_function=acq_func,
                        bounds=X_bounds,
                        q=q_design,
                        num_restarts=NUM_RESTARTS,
                        raw_samples=RAW_SAMPLES, 
                        options=OPTIONS,
                        sequential=True,
                    )

                Y_next = multioutput_fun(X_next)

                # update the observation
                X_BO = torch.cat((X_BO, X_next))
                Y_BO = torch.cat((Y_BO, Y_next))

                utility_record = UtilityFunction(Y_BO)
                print('the best utility is: ',utility_record.max())
               

                # record the utility
                utility_record = UtilityFunction(Y_BO)
                try:
                        np.savetxt(noise_type+'/MOBO/'+results_filename, utility_record.numpy())
                except:
                        os.makedirs(noise_type+'/MOBO/', exist_ok=True)
                

            
        else:
            print('please give an index when running .py file!')