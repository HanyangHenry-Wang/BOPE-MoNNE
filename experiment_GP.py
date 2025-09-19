if __name__ == '__main__':
    import os
    script_dir = os.path.dirname(os.path.abspath(__file__))
    import sys
    
    import numpy as np
    import torch
    from botorch.sampling.normal import SobolQMCNormalSampler
    from botorch.optim import optimize_acqf
    from botorch.utils.multi_objective.pareto import is_non_dominated
    from botorch.test_functions.multi_objective import DTLZ2, ZDT1, VehicleSafety
    from bope.problem import VLMOP3,NegativeVehicleSafety,KumaraswamyCDFProduct,AdaptedOSY,CarCabDesign
    from bope.problem import LinearUtility,ExponentialUtility,CobbDouglas,QuadraticUtility, LinearExponential
    from bope.utilis import (get_initial_points,get_corresponding_XY_pairs,
                            generate_new_pair,pairwise_comparison_choice_noise,pairwise_comparison_utility_noise,
                            pairwise_comparison_GP,generate_all_pairs,find_all_diff_indices)
    from bope.acquisition import DEUBO_GP,EUBO_observed_GP
    from bope.model import fit_outcome_model,fit_pref_model_GP
    from botorch.acquisition.logei import qLogNoisyExpectedImprovement
    from botorch.acquisition import LearnedObjective
    from botorch.acquisition.analytic import PosteriorMean
    from bope.acquisition import qExpectedUtilityOfBestOption    
    import random
    from bope.variables import NUM_RESTARTS,RAW_SAMPLES,OPTIONS 
    
    import warnings
    warnings.filterwarnings("ignore")
    
    torch.set_default_dtype(torch.double)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.double
    
    
    noise_type = 'utility_noise' # 'choice_noise' or 'utility_noise'
    preference_noise = 0.1
    

    if preference_noise == 0.0:
        
        print('we have no noise')
        
        noise_type = 'no_noise'
        pairwise_comparison_function = pairwise_comparison_choice_noise 

    else:
        
        print('we have noise in pairwise comparison')
        
        if noise_type == 'choice_noise':
        
            print('noise in preference and we will adopt MentorNet to filter noise')
            pairwise_comparison_function = pairwise_comparison_choice_noise


        elif noise_type == 'utility_noise':
        
            print('noise in utility function')
            pairwise_comparison_function = pairwise_comparison_utility_noise


    

    ########################### define the problem #############################################3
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
    temp['UtilityFunction'] = LinearUtility(theta=torch.tensor([3.5,6.5]))  
    temp['exp_num'] = 30
    temp['best_U'] = -3.5
    problem_information.append(temp)
    
    
    temp={}
    temp['experiment_name'] = 'VLMOP3_ExponentialUtility' 
    temp['input_dim'] = 2
    temp['output_dim'] = 3
    temp['multioutput_fun'] = VLMOP3()
    temp['UtilityFunction'] = ExponentialUtility(theta=torch.tensor([0.35]))  
    temp['exp_num'] = 50
    temp['best_U'] = -181.1189064775784
    problem_information.append(temp)
    

    temp={}
    temp['experiment_name'] = 'OSY_Quadratic' 
    temp['input_dim'] = 6
    temp['output_dim'] = 8
    temp['multioutput_fun'] = AdaptedOSY(noise_std=0.) 
    temp['UtilityFunction'] = QuadraticUtility() 
    temp['exp_num'] = 50
    temp['best_U'] = 305.4552
    problem_information.append(temp)
    


    temp={}
    temp['experiment_name'] = 'VehicleSafety_KumaraswamyCDF'   
    temp['input_dim'] = 5
    temp['output_dim'] = 3
    temp['multioutput_fun'] = NegativeVehicleSafety(noise_std=0.)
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
    temp['UtilityFunction'] = CobbDouglas(theta=torch.tensor([0.75,0.5,0.5,0.3,0.7,0.5,0.65,0.8,0.55])) 
    temp['exp_num'] = 50
    temp['best_U'] =  40.436247758433794
    problem_information.append(temp)

    
    ###############################################################
    
    sample_num = 32
    sampling_policy_name = 'GP'+str(sample_num)
        
    for information in problem_information:
        
        # read the information
        experiment_name = information['experiment_name'] 
        input_dim = information['input_dim'] 
        output_dim = information['output_dim'] 
        multioutput_fun = information['multioutput_fun']
        UtilityFunction = information['UtilityFunction'] 
        exp_num = information['exp_num'] 
        best_U = information['best_U'] 
        
        
        if input_dim<=5:
            NUM_Y_INITIAL = 16
            NUM_PAIRS = 10
        else:
            NUM_Y_INITIAL = 32
            NUM_PAIRS = 20


            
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

            # Find the initial pairwise comparison in the Pareto Front
            X_pareto, Y_pareto = X_BO[is_non_dominated(Y_BO)],Y_BO[is_non_dominated(Y_BO)]

            pairwise_information = {'X':[],'Y':[],'prefer':[]}
            num_pairs = NUM_PAIRS  # Specify the number of initial pairs you want
            results = get_corresponding_XY_pairs(X_pareto, Y_pareto, num_pairs)
            for element in results:
                pairwise_information['Y'].append(element[2:])

                prefer_res = pairwise_comparison_function(UtilityFunction,element[2:],noise=preference_noise)
                pairwise_information['prefer'].append(prefer_res)
                

            # experiment run
            
            train = True
            
            for iter in range(exp_num):
                
                print('Y pair: ',len(pairwise_information['Y']))
                
                if preference_noise > 0.0:
                    
            
                    X_pareto, Y_pareto = X_BO[is_non_dominated(Y_BO)],Y_BO[is_non_dominated(Y_BO)]
                    pairwise_information_noiseless = {'X':[],'Y':[],'prefer':[]}
                    
                    for y_pair in pairwise_information['Y']:
                        pairwise_information_noiseless['Y'].append(y_pair)
                     
                        prefer_res = pairwise_comparison_function(UtilityFunction,y_pair,noise=0.)
                        pairwise_information_noiseless['prefer'].append(prefer_res)
                    
                    diff_list = find_all_diff_indices(pairwise_information_noiseless['prefer'],pairwise_information['prefer'] )
                    print('difference between noise and no-noise: ',diff_list)
                    
                    #save the error index
                    ErrorIndexList_filename = experiment_name+ '_ErrorIndexList_'+ str(experiment_number)
                    diff_list.insert(0, -1)           
                
                if train:
                    
                    print('run index: ',iter)

                    random.seed(iter)
                    torch.manual_seed(iter)

                    # Build the output surrogate model
                    output_model = fit_outcome_model(X=X_BO, Y=Y_BO, X_bounds=X_bounds)
                    
                    # Build the utility surrogate model 
                    Y_stacked_tensor,comps = pairwise_comparison_GP(pairwise_information,UtilityFunction,input_dim,output_dim)
                    pref_model = fit_pref_model_GP(Y_stacked_tensor, comps)
                    pref_obj = LearnedObjective(pref_model=pref_model,sample_shape=torch.Size([sample_num]))

                    posterior = pref_model.posterior(X=Y_BO)
                    utility_mean = posterior.mean.squeeze(-2).squeeze(-1)  
                    max_utility_index = torch.argmax(utility_mean)
                    Y_estimated_utility_max =  Y_BO[max_utility_index]

                    sampler = SobolQMCNormalSampler(sample_shape=torch.Size([sample_num]))
                    acqf = qLogNoisyExpectedImprovement(
                            model=output_model,
                            objective=pref_obj,
                            X_baseline=X_BO,
                            sampler=sampler,
                            prune_baseline=True)

                    torch.manual_seed(1234+iter)
                    X_next, val = optimize_acqf(
                            acq_function=acqf,
                            bounds=X_bounds,
                            q=q_design,
                            num_restarts=NUM_RESTARTS,
                            raw_samples=RAW_SAMPLES,
                            options=OPTIONS)
                    

                    Y_next = multioutput_fun(X_next)

                    # update the observation
                    X_BO = torch.cat((X_BO, X_next))
                    Y_BO = torch.cat((Y_BO, Y_next))

                    utility_record = UtilityFunction(Y_BO)
                    print('the best utility is: ',utility_record.max())
                    
                    
                    if best_U - utility_record.max()<10**(-5.):
                        train= False
                        
                    
                    ############## preference choice (EUBO) ##########################################
                    X_pareto, Y_pareto = X_BO[is_non_dominated(Y_BO)],Y_BO[is_non_dominated(Y_BO)]
                    
                    if iter<exp_num-1: # in the last step, we do not have to learn preference 
                        
                        

                        print('EUBO search on the observed outputs')  
                        all_candidates = generate_all_pairs(Y_BO,pairwise_information['Y'])
                        Y_new_pair_list = EUBO_observed_GP(pref_model,all_candidates,q_preference) 
                        

                        # # If we can compare anything
                        # pref_obj = LearnedObjective(pref_model=pref_model,sample_shape=torch.Size([32]))
                        # acqf =    qExpectedUtilityOfBestOption( 
                        #                                     model=output_model,
                        #                                     objective=pref_obj,
                        #                                     sampler=sampler)
                        
                        
                        # cand_X, acqf_val = optimize_acqf(
                        #     acq_function=acqf,
                        #     q=2*q_preference,
                        #     bounds=X_bounds,
                        #     num_restarts=NUM_RESTARTS,
                        #     raw_samples=RAW_SAMPLES,  # used for intialization heuristic
                        # )
                      
                        
                        # posterior_X = output_model.posterior(cand_X)
                        # sampler_1 =  SobolQMCNormalSampler(sample_shape=torch.Size([1]))
                        # Y_samples = sampler_1(posterior_X).reshape(2*q_preference,output_dim)
                        # Y_samples = Y_samples.detach()
                        
                        
                        # Y_new_pair_list = []
                        
                        # for ii in range(q_preference):
                        #     Y_new_pair = (Y_samples[2*ii].reshape(-1,),Y_samples[2*ii+1].reshape(-1,))
                        #     Y_new_pair_list.append(Y_new_pair)
                            
                 
                        # Here we ask the DM about his preference
                        random.seed(1234+experiment_number+iter)
                        torch.manual_seed(1234+experiment_number+iter)
                        
                        for ii in range(q_preference):
                            
                            pair_temp = Y_new_pair_list[ii]
                            print('compare pair: ',pair_temp)
                            pairwise_information['Y'].append(pair_temp)  # compare the new observation and the past best observation
                            prefer_res = pairwise_comparison_function(UtilityFunction,pair_temp,noise=preference_noise)
                            pairwise_information['prefer'].append(prefer_res)
                            


                    # record the utility
                    utility_record = UtilityFunction(Y_BO)

                    try:
                        np.savetxt(noise_type+'/GP_EUBO/'+results_filename, utility_record.numpy())
                    except:
                        os.makedirs(noise_type+'/GP_EUBO/', exist_ok=True)
                    

                 
                  
                else:
                    print('very good performance, so we stop early!')
                    break   
            
        else:
            print('please give an index when running .py file!')